#!/usr/bin/env python3
"""Convert marked 10Hz Go2 captures into NaVILA-style SFT data.

Input layout:
  marked_capture/<session>/
    samples.csv   # 10Hz image + pose rows
    markers.csv   # Enter-marked semantic waypoints
    images/*.jpg

The converter cuts long demonstrations into marker-to-marker sub-trajectories
and greedily extracts clean NaVILA middle-level actions from the dense pose
stream.  The base action unit is 0.25m / 15deg; by default we allow 1--3 units
so that labels match the existing NaVILA dog data convention:
  move forward 25/50/75 cm, turn left/right 15/30/45 degree, stop.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


STOP_TEXT = "I think I should stop because I have finished the instruction."


@dataclass(frozen=True)
class Sample:
    sample_id: int
    image_file: str
    image_receive_time_ns: int
    pose_time_ns: int
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Marker:
    marker_id: int
    sample_id: int
    image_file: str
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Endpoint:
    key: str
    sample_id: int
    image_file: str
    label: str
    source: str


@dataclass(frozen=True)
class Segment:
    segment_id: str
    session: str
    start: Endpoint
    end: Endpoint


@dataclass(frozen=True)
class CandidateAction:
    kind: str
    target_units: int
    target_value: float
    future_index: int
    score: float
    forward_m: float
    lateral_m: float
    yaw_deg: float


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def as_float(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def as_int(row: dict, key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, default)))
    except (TypeError, ValueError):
        return default


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def read_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_samples(session_dir: Path) -> List[Sample]:
    rows = read_csv(session_dir / "samples.csv")
    samples = [
        Sample(
            sample_id=as_int(row, "sample_id"),
            image_file=row["image_file"],
            image_receive_time_ns=as_int(row, "image_receive_time_ns"),
            pose_time_ns=as_int(row, "pose_host_receive_time_ns"),
            x=as_float(row, "x_m"),
            y=as_float(row, "y_m"),
            yaw=as_float(row, "yaw_rad"),
        )
        for row in rows
    ]
    samples.sort(key=lambda sample: sample.sample_id)
    for index, sample in enumerate(samples):
        if sample.sample_id != index:
            raise ValueError(f"{session_dir}: expected contiguous sample_id, got {sample.sample_id} at {index}")
        image_path = session_dir / sample.image_file
        if not image_path.is_file():
            raise FileNotFoundError(f"missing image: {image_path}")
    return samples


def load_markers(session_dir: Path) -> List[Marker]:
    rows = read_csv(session_dir / "markers.csv")
    markers = [
        Marker(
            marker_id=as_int(row, "marker_id"),
            sample_id=as_int(row, "latest_sample_id"),
            image_file=row["latest_image_file"],
            x=as_float(row, "x_m"),
            y=as_float(row, "y_m"),
            yaw=as_float(row, "yaw_rad"),
        )
        for row in rows
    ]
    markers.sort(key=lambda marker: marker.sample_id)
    return markers


def load_label_map(path: Optional[Path]) -> Dict[str, str]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("--label_map must be a JSON object: endpoint_key -> label")
    return {str(key): str(value).strip() for key, value in data.items() if str(value).strip()}


def default_label_for_key(key: str) -> str:
    if key.endswith(":sample0"):
        return "starting area"
    return "unknown place"


def endpoint_from_sample0(session: str, sample: Sample, label_map: Dict[str, str]) -> Endpoint:
    key = f"{session}:sample0"
    return Endpoint(
        key=key,
        sample_id=sample.sample_id,
        image_file=sample.image_file,
        label=label_map.get(key, default_label_for_key(key)),
        source="sample0",
    )


def endpoint_from_marker(session: str, marker: Marker, label_map: Dict[str, str]) -> Endpoint:
    key = f"{session}:M{marker.marker_id}"
    return Endpoint(
        key=key,
        sample_id=marker.sample_id,
        image_file=marker.image_file,
        label=label_map.get(key, default_label_for_key(key)),
        source=f"M{marker.marker_id}",
    )


def build_segments(
    session: str,
    samples: Sequence[Sample],
    markers: Sequence[Marker],
    label_map: Dict[str, str],
    include_pre_first: bool,
    min_pre_first_frames: int,
    min_segment_translation_m: float,
    min_segment_yaw_deg: float,
) -> List[Segment]:
    if not samples or not markers:
        return []

    endpoints = [endpoint_from_marker(session, marker, label_map) for marker in markers]
    segments: List[Segment] = []

    if include_pre_first:
        start = endpoint_from_sample0(session, samples[0], label_map)
        end = endpoints[0]
        if end.sample_id - start.sample_id >= min_pre_first_frames and segment_has_motion(
            samples[start.sample_id],
            samples[end.sample_id],
            min_segment_translation_m,
            min_segment_yaw_deg,
        ):
            segments.append(Segment(f"{session}_S00_sample0_to_M{markers[0].marker_id}", session, start, end))

    for index in range(len(endpoints) - 1):
        start = endpoints[index]
        end = endpoints[index + 1]
        if end.sample_id <= start.sample_id:
            continue
        if not segment_has_motion(
            samples[start.sample_id],
            samples[end.sample_id],
            min_segment_translation_m,
            min_segment_yaw_deg,
        ):
            continue
        segments.append(
            Segment(
                f"{session}_S{index + 1:02d}_M{markers[index].marker_id}_to_M{markers[index + 1].marker_id}",
                session,
                start,
                end,
            )
        )
    return segments


def segment_has_motion(
    start: Sample,
    end: Sample,
    min_translation_m: float,
    min_yaw_deg: float,
) -> bool:
    translation = math.hypot(end.x - start.x, end.y - start.y)
    yaw_deg = abs(math.degrees(wrap_to_pi(end.yaw - start.yaw)))
    return translation >= min_translation_m or yaw_deg >= min_yaw_deg


def relative_delta(start: Sample, end: Sample) -> Tuple[float, float, float]:
    dx_world = end.x - start.x
    dy_world = end.y - start.y
    forward = math.cos(start.yaw) * dx_world + math.sin(start.yaw) * dy_world
    lateral = -math.sin(start.yaw) * dx_world + math.cos(start.yaw) * dy_world
    yaw_deg = math.degrees(wrap_to_pi(end.yaw - start.yaw))
    return forward, lateral, yaw_deg


def future_window(current_index: int, end_index: int, args: argparse.Namespace) -> Iterable[int]:
    first = current_index + args.min_future_frames
    last = min(end_index, current_index + args.max_search_frames)
    return range(first, last + 1)


def find_action(
    samples: Sequence[Sample],
    current_index: int,
    end_index: int,
    args: argparse.Namespace,
) -> Optional[CandidateAction]:
    if current_index >= end_index:
        return None

    max_units = max(1, min(args.max_atomic_steps, 3))
    forward_targets = [args.atomic_forward_m * units for units in range(max_units, 0, -1)]
    turn_targets = [args.atomic_turn_deg * units for units in range(max_units, 0, -1)]

    candidates: List[CandidateAction] = []
    start = samples[current_index]
    for future_index in future_window(current_index, end_index, args):
        forward_m, lateral_m, yaw_deg = relative_delta(start, samples[future_index])

        for target_m in forward_targets:
            units = int(round(target_m / args.atomic_forward_m))
            forward_error = abs(forward_m - target_m)
            if (
                forward_error <= args.forward_tolerance_m
                and abs(lateral_m) <= args.forward_lateral_tolerance_m
                and abs(yaw_deg) <= args.forward_yaw_tolerance_deg
                and forward_m > 0.0
            ):
                score = (
                    forward_error / max(args.forward_tolerance_m, 1e-6)
                    + abs(lateral_m) / max(args.forward_lateral_tolerance_m, 1e-6)
                    + abs(yaw_deg) / max(args.forward_yaw_tolerance_deg, 1e-6)
                    - args.long_action_bonus * units
                )
                candidates.append(
                    CandidateAction(
                        kind="forward",
                        target_units=units,
                        target_value=target_m,
                        future_index=future_index,
                        score=score,
                        forward_m=forward_m,
                        lateral_m=lateral_m,
                        yaw_deg=yaw_deg,
                    )
                )

        abs_yaw = abs(yaw_deg)
        for target_deg in turn_targets:
            units = int(round(target_deg / args.atomic_turn_deg))
            yaw_error = abs(abs_yaw - target_deg)
            if (
                yaw_error <= args.turn_tolerance_deg
                and abs(forward_m) <= args.turn_forward_tolerance_m
                and abs(lateral_m) <= args.turn_lateral_tolerance_m
                and abs_yaw > 0.0
            ):
                score = (
                    yaw_error / max(args.turn_tolerance_deg, 1e-6)
                    + abs(forward_m) / max(args.turn_forward_tolerance_m, 1e-6)
                    + abs(lateral_m) / max(args.turn_lateral_tolerance_m, 1e-6)
                    - args.long_action_bonus * units
                )
                candidates.append(
                    CandidateAction(
                        kind="turn_left" if yaw_deg > 0 else "turn_right",
                        target_units=units,
                        target_value=target_deg,
                        future_index=future_index,
                        score=score,
                        forward_m=forward_m,
                        lateral_m=lateral_m,
                        yaw_deg=yaw_deg,
                    )
                )

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item.score, item.future_index))
    return candidates[0]


def action_to_text(action: CandidateAction) -> str:
    if action.kind == "forward":
        return f"The next action is move forward {int(round(action.target_value * 100))} cm."
    direction = "left" if action.kind == "turn_left" else "right"
    return f"The next action is turn {direction} {int(round(action.target_value))} degree."


def make_instruction(start_label: str, end_label: str) -> str:
    start_label = start_label.strip() or "current location"
    end_label = end_label.strip() or "target location"

    start_phrases = {
        "closed door": "in front of the closed door",
        "open door": "in front of the open door",
        "cabinet": "in front of the cabinet",
        "glass door": "in front of the glass door",
        "inside the room": "inside the room",
    }
    end_clauses = {
        "closed door": "the closed door and stop in front of it",
        "open door": "the open door and stop in front of it",
        "cabinet": "the cabinet and stop in front of it",
        "glass door": "the glass door and stop in front of it",
        "curtain": "the curtain and stop in front of it",
        "inside the room": "inside the room and stop there",
    }

    if end_label == "unknown place":
        start_phrase = start_phrases.get(start_label, f"the {start_label}")
        return f"Navigate from {start_phrase} to the target location and stop."
    if start_label == "unknown place":
        end_clause = end_clauses.get(end_label, f"the {end_label} and stop there")
        return f"Navigate to {end_clause}."
    start_phrase = start_phrases.get(start_label, f"the {start_label}")
    end_clause = end_clauses.get(end_label, f"the {end_label} and stop there")
    return f"Navigate from {start_phrase} to {end_clause}."


def copy_or_link(source: Path, destination: Path, mode: str) -> None:
    if destination.exists() or destination.is_symlink():
        return
    ensure_dir(destination.parent)
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        destination.symlink_to(source.resolve())


def materialize_image(
    session_dir: Path,
    session: str,
    image_file: str,
    output_train: Path,
    image_mode: str,
    output_prefix: str = "",
) -> str:
    source = session_dir / image_file
    if not source.is_file():
        raise FileNotFoundError(f"missing image: {source}")
    destination_relative = f"{session}/{source.name}"
    if output_prefix:
        destination_relative = f"{output_prefix.strip('/')}/{destination_relative}"
    copy_or_link(source, output_train / destination_relative, image_mode)
    return destination_relative


def uniform_context(paths: Sequence[str], current_index: int, num_frames: int) -> List[str]:
    if current_index < 0 or current_index >= len(paths):
        raise IndexError(f"invalid current index: {current_index}")
    available = list(paths[: current_index + 1])
    if len(available) <= num_frames:
        return available
    history_slots = num_frames - 1
    latest = len(available) - 1
    selected = [int(slot * latest / history_slots) for slot in range(history_slots)]
    return [available[index] for index in selected] + [available[-1]]


def build_segment_samples(
    session_dir: Path,
    samples: Sequence[Sample],
    segment: Segment,
    output_train: Path,
    args: argparse.Namespace,
) -> Tuple[List[dict], dict]:
    instruction = make_instruction(segment.start.label, segment.end.label)
    keyframe_sample_ids: List[int] = [segment.start.sample_id]
    keyframe_paths: List[str] = [
        materialize_image(
            session_dir,
            segment.session,
            segment.start.image_file,
            output_train,
            args.image_mode,
            getattr(args, "output_image_prefix", ""),
        )
    ]
    examples: List[dict] = []
    action_rows: List[dict] = []
    stats: Counter = Counter()

    current_index = segment.start.sample_id
    no_match_skips = 0
    while current_index < segment.end.sample_id:
        action = find_action(samples, current_index, segment.end.sample_id, args)
        if action is None:
            no_match_skips += 1
            current_index = min(segment.end.sample_id, current_index + args.no_match_skip_frames)
            if current_index not in keyframe_sample_ids and current_index < segment.end.sample_id:
                # Do not add messy skipped frames to the visual history; they were
                # not supervised and can make the episode history noisy.
                pass
            continue

        # A failed match may advance current_index by several raw frames.  The
        # action below is computed from that later observation, so it must be
        # present as the current (latest) visual keyframe.  Omitting it silently
        # pairs an action from sample N with an older image from sample N-k.
        if current_index != keyframe_sample_ids[-1]:
            current_sample = samples[current_index]
            keyframe_sample_ids.append(current_index)
            keyframe_paths.append(
                materialize_image(
                    session_dir,
                    segment.session,
                    current_sample.image_file,
                    output_train,
                    args.image_mode,
                    getattr(args, "output_image_prefix", ""),
                )
            )

        current_keyframe_index = len(keyframe_paths) - 1
        frame_paths = uniform_context(keyframe_paths, current_keyframe_index, args.num_video_frames)
        current = samples[current_index]
        future = samples[action.future_index]
        sample = {
            "video_id": segment.segment_id,
            "frames": frame_paths,
            "q": instruction,
            "a": action_to_text(action),
            "meta": {
                "source": "marked_capture",
                "history_mode": "uniform_segment_action_keyframe_history",
                "session": segment.session,
                "segment_id": segment.segment_id,
                "segment_start_key": segment.start.key,
                "segment_end_key": segment.end.key,
                "segment_start_label": segment.start.label,
                "segment_end_label": segment.end.label,
                "current_sample_id": current.sample_id,
                "future_sample_id": future.sample_id,
                "current_image_file": current.image_file,
                "future_image_file": future.image_file,
                "action_kind": action.kind,
                "atomic_steps": action.target_units,
                "target_value": round(action.target_value, 6),
                "delta_forward_m": round(action.forward_m, 4),
                "delta_lateral_m": round(action.lateral_m, 4),
                "delta_yaw_deg": round(action.yaw_deg, 3),
                "score": round(action.score, 4),
            },
        }
        examples.append(sample)
        stats[action.kind] += 1
        stats[f"chunk_{action.target_units}"] += 1
        action_rows.append(sample["meta"])

        current_index = action.future_index
        if current_index not in keyframe_sample_ids:
            keyframe_sample_ids.append(current_index)
            keyframe_paths.append(
                materialize_image(
                    session_dir,
                    segment.session,
                    future.image_file,
                    output_train,
                    args.image_mode,
                    getattr(args, "output_image_prefix", ""),
                )
            )

    if examples:
        if segment.end.sample_id not in keyframe_sample_ids:
            keyframe_sample_ids.append(segment.end.sample_id)
            keyframe_paths.append(
                materialize_image(
                    session_dir,
                    segment.session,
                    segment.end.image_file,
                    output_train,
                    args.image_mode,
                    getattr(args, "output_image_prefix", ""),
                )
            )
        stop_keyframe_index = len(keyframe_paths) - 1
        examples.append(
            {
                "video_id": segment.segment_id,
                "frames": uniform_context(keyframe_paths, stop_keyframe_index, args.num_video_frames),
                "q": instruction,
                "a": STOP_TEXT,
                "meta": {
                    "source": "marked_capture",
                    "history_mode": "uniform_segment_action_keyframe_history",
                    "session": segment.session,
                    "segment_id": segment.segment_id,
                    "segment_start_key": segment.start.key,
                    "segment_end_key": segment.end.key,
                    "segment_start_label": segment.start.label,
                    "segment_end_label": segment.end.label,
                    "current_sample_id": segment.end.sample_id,
                    "current_image_file": segment.end.image_file,
                    "action_kind": "stop",
                },
            }
        )
        stats["stop"] += 1

    manifest = {
        "segment_id": segment.segment_id,
        "session": segment.session,
        "instruction": instruction,
        "start": segment.start.__dict__,
        "end": segment.end.__dict__,
        "num_examples": len(examples),
        "num_action_examples": len(action_rows),
        "no_match_skips": no_match_skips,
        "stats": dict(stats),
        "actions": action_rows,
    }
    return examples, manifest


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def endpoint_review_rows(
    session: str,
    session_dir: Path,
    samples: Sequence[Sample],
    markers: Sequence[Marker],
    label_map: Dict[str, str],
) -> List[dict]:
    rows: List[dict] = []
    sample0 = endpoint_from_sample0(session, samples[0], label_map)
    rows.append(
        {
            "endpoint_key": sample0.key,
            "session": session,
            "source": sample0.source,
            "sample_id": sample0.sample_id,
            "label": sample0.label,
            "image_file": str(session_dir / sample0.image_file),
            "x_m": samples[0].x,
            "y_m": samples[0].y,
            "yaw_deg": math.degrees(samples[0].yaw),
        }
    )
    for marker in markers:
        endpoint = endpoint_from_marker(session, marker, label_map)
        rows.append(
            {
                "endpoint_key": endpoint.key,
                "session": session,
                "source": endpoint.source,
                "sample_id": endpoint.sample_id,
                "label": endpoint.label,
                "image_file": str(session_dir / endpoint.image_file),
                "x_m": marker.x,
                "y_m": marker.y,
                "yaw_deg": math.degrees(marker.yaw),
            }
        )
    return rows


def discover_sessions(input_root: Path) -> List[Path]:
    return sorted(path for path in input_root.iterdir() if (path / "samples.csv").is_file() and (path / "markers.csv").is_file())


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_root", type=Path, default=repo_root / "data_dog" / "marked_capture")
    parser.add_argument("--output_root", type=Path, default=repo_root / "data_dog" / "NaVILA-RealNav-Dog-Marked")
    parser.add_argument("--label_map", type=Path, default=None)
    parser.add_argument("--num_video_frames", type=int, default=8)
    parser.add_argument("--image_mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--include_pre_first", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min_pre_first_frames", type=int, default=10)
    parser.add_argument("--min_segment_translation_m", type=float, default=0.25)
    parser.add_argument("--min_segment_yaw_deg", type=float, default=15.0)
    parser.add_argument("--atomic_forward_m", type=float, default=0.25)
    parser.add_argument("--atomic_turn_deg", type=float, default=15.0)
    parser.add_argument("--max_atomic_steps", type=int, default=3)
    parser.add_argument("--min_future_frames", type=int, default=2)
    parser.add_argument("--max_search_frames", type=int, default=120)
    parser.add_argument("--no_match_skip_frames", type=int, default=3)
    parser.add_argument("--forward_tolerance_m", type=float, default=0.07)
    parser.add_argument("--forward_lateral_tolerance_m", type=float, default=0.12)
    parser.add_argument("--forward_yaw_tolerance_deg", type=float, default=10.0)
    parser.add_argument("--turn_tolerance_deg", type=float, default=7.0)
    parser.add_argument("--turn_forward_tolerance_m", type=float, default=0.15)
    parser.add_argument("--turn_lateral_tolerance_m", type=float, default=0.12)
    parser.add_argument("--long_action_bonus", type=float, default=0.18)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions = discover_sessions(args.input_root)
    if not sessions:
        raise FileNotFoundError(f"no marked sessions found under {args.input_root}")

    output_train = args.output_root / "train"
    manifest_dir = args.output_root / "manifests"
    ensure_dir(output_train)
    ensure_dir(manifest_dir)

    label_map = load_label_map(args.label_map)
    all_examples: List[dict] = []
    all_segment_rows: List[dict] = []
    all_endpoint_rows: List[dict] = []
    overall_stats: Counter = Counter()
    per_session_summary: List[dict] = []

    for session_dir in sessions:
        session = session_dir.name
        samples = load_samples(session_dir)
        markers = load_markers(session_dir)
        all_endpoint_rows.extend(endpoint_review_rows(session, session_dir, samples, markers, label_map))
        segments = build_segments(
            session,
            samples,
            markers,
            label_map,
            args.include_pre_first,
            args.min_pre_first_frames,
            args.min_segment_translation_m,
            args.min_segment_yaw_deg,
        )
        session_stats: Counter = Counter()
        segment_summaries: List[dict] = []
        for segment in segments:
            examples, manifest = build_segment_samples(session_dir, samples, segment, output_train, args)
            all_examples.extend(examples)
            session_stats.update(manifest["stats"])
            overall_stats.update(manifest["stats"])
            segment_summaries.append(manifest)
            all_segment_rows.append(
                {
                    "segment_id": segment.segment_id,
                    "session": session,
                    "start_key": segment.start.key,
                    "start_label": segment.start.label,
                    "start_sample_id": segment.start.sample_id,
                    "end_key": segment.end.key,
                    "end_label": segment.end.label,
                    "end_sample_id": segment.end.sample_id,
                    "instruction": manifest["instruction"],
                    "num_examples": manifest["num_examples"],
                    "num_action_examples": manifest["num_action_examples"],
                    "no_match_skips": manifest["no_match_skips"],
                }
            )

        (manifest_dir / f"{session}.json").write_text(
            json.dumps(
                {
                    "session": session,
                    "num_samples": len(samples),
                    "num_markers": len(markers),
                    "num_segments": len(segments),
                    "stats": dict(session_stats),
                    "segments": segment_summaries,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        per_session_summary.append(
            {
                "session": session,
                "num_samples": len(samples),
                "num_markers": len(markers),
                "num_segments": len(segments),
                "num_examples": sum(item["num_examples"] for item in segment_summaries),
                "stats": dict(session_stats),
            }
        )
        print(
            f"[Session] {session}: samples={len(samples)} markers={len(markers)} "
            f"segments={len(segments)} examples={per_session_summary[-1]['num_examples']} stats={dict(session_stats)}"
        )

    if not all_examples:
        raise RuntimeError("no NaVILA examples generated; relax thresholds or inspect marker labels/poses")

    annotations_path = args.output_root / "annotations.json"
    annotations_path.write_text(json.dumps(all_examples, ensure_ascii=False, indent=2), encoding="utf-8")

    write_csv(
        args.output_root / "segments.csv",
        all_segment_rows,
        [
            "segment_id",
            "session",
            "start_key",
            "start_label",
            "start_sample_id",
            "end_key",
            "end_label",
            "end_sample_id",
            "instruction",
            "num_examples",
            "num_action_examples",
            "no_match_skips",
        ],
    )
    write_csv(
        args.output_root / "label_review.csv",
        all_endpoint_rows,
        ["endpoint_key", "session", "source", "sample_id", "label", "image_file", "x_m", "y_m", "yaw_deg"],
    )

    summary = {
        "converter": Path(__file__).name,
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "label_map": str(args.label_map) if args.label_map else None,
        "num_sessions": len(sessions),
        "num_segments": len(all_segment_rows),
        "num_examples": len(all_examples),
        "action_stats": dict(overall_stats),
        "history_mode": "uniform_segment_action_keyframe_history",
        "atomic_forward_m": args.atomic_forward_m,
        "atomic_turn_deg": args.atomic_turn_deg,
        "max_atomic_steps": args.max_atomic_steps,
        "thresholds": {
            "forward_tolerance_m": args.forward_tolerance_m,
            "forward_lateral_tolerance_m": args.forward_lateral_tolerance_m,
            "forward_yaw_tolerance_deg": args.forward_yaw_tolerance_deg,
            "turn_tolerance_deg": args.turn_tolerance_deg,
            "turn_forward_tolerance_m": args.turn_forward_tolerance_m,
            "turn_lateral_tolerance_m": args.turn_lateral_tolerance_m,
        },
        "sessions": per_session_summary,
    }
    (args.output_root / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done: {annotations_path}")
    print(f"Done: {args.output_root / 'conversion_summary.json'}")
    print(f"Review labels: {args.output_root / 'label_review.csv'}")
    print(f"Review segments: {args.output_root / 'segments.csv'}")


if __name__ == "__main__":
    main()
