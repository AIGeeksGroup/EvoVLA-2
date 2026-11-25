#!/usr/bin/env python3
"""Build the reviewed old + 2026-08-05 manual Go2 NaVILA SFT dataset.

The raw datasets are immutable inputs.  The default output contains image
symlinks, cleaned annotations, episode manifests, exclusion reasons, and a
directed-task overview.  Use a different output root with ``--image-mode copy``
later to materialize a self-contained physical-image copy.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

import convert_marked_capture_to_navila_vlnce_dog as conv


POINT_LABELS = {
    1: "wall-side starting point",
    2: "curtain",
    3: "wall-end area",
    4: "open door",
    5: "inside the room",
    6: "pillar area",
    7: "cabinet",
    8: "glass door",
}

WAYPOINTS = [
    {
        "waypoint": "window-side starting point",
        "sources": "old",
        "meaning_zh": "靠窗起点",
        "terminal_rule": "stop there",
    },
    {
        "waypoint": "wall-side starting point",
        "sources": "old+new P1",
        "meaning_zh": "靠墙起点",
        "terminal_rule": "stop there",
    },
    {
        "waypoint": "curtain",
        "sources": "old+new P2",
        "meaning_zh": "窗帘位置；不同观察角度仍是同一点位",
        "terminal_rule": "stop in front of it",
    },
    {
        "waypoint": "table area",
        "sources": "old",
        "meaning_zh": "桌子旁",
        "terminal_rule": "stop there",
    },
    {
        "waypoint": "wall-end area",
        "sources": "new P3",
        "meaning_zh": "墙头边；与桌子旁分开",
        "terminal_rule": "stop there",
    },
    {
        "waypoint": "pillar area",
        "sources": "old+new P6",
        "meaning_zh": "柱子旁；面向门或柜子只属于朝向差异",
        "terminal_rule": "stop there",
    },
    {
        "waypoint": "cabinet",
        "sources": "old+new P7",
        "meaning_zh": "柜子前",
        "terminal_rule": "stop in front of it",
    },
    {
        "waypoint": "closed door",
        "sources": "old",
        "meaning_zh": "关着的门前",
        "terminal_rule": "stop in front of the closed door",
    },
    {
        "waypoint": "open door",
        "sources": "new P4",
        "meaning_zh": "开着的门前；与关门门前分开",
        "terminal_rule": "stop in front of the open door",
    },
    {
        "waypoint": "inside the room",
        "sources": "new P5",
        "meaning_zh": "门内/室内",
        "terminal_rule": "stop inside the room",
    },
    {
        "waypoint": "glass door",
        "sources": "new P8",
        "meaning_zh": "玻璃门前",
        "terminal_rule": "stop in front of it",
    },
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def action_kind(example: dict[str, Any]) -> str:
    kind = str(example.get("meta", {}).get("action_kind") or "")
    if kind:
        return kind
    answer = str(example.get("a", ""))
    if "move forward" in answer:
        return "forward"
    if "turn left" in answer:
        return "turn_left"
    if "turn right" in answer:
        return "turn_right"
    if "stop" in answer:
        return "stop"
    return "unknown"


def old_endpoint_labels(example: dict[str, Any]) -> tuple[str, str]:
    meta = example.get("meta", {})
    start = str(meta.get("segment_start_label") or "").strip()
    end = str(meta.get("segment_end_label") or "").strip()
    if start and end:
        return start, end
    match = re.match(
        r"^Navigate from the (.+?) to the (.+?) and stop(?: in front of it)?\.$",
        str(example.get("q", "")),
    )
    if match:
        return start or match.group(1), end or match.group(2)
    return start or "unknown", end or "unknown"


def old_keys(example: dict[str, Any], source: str) -> tuple[str, str]:
    meta = example.get("meta", {})
    start = str(meta.get("segment_start_key") or "")
    end = str(meta.get("segment_end_key") or "")
    if start and end:
        return start, end
    session = str(meta.get("session") or example.get("video_id") or "unknown")
    return f"{source}/{session}:start", f"{source}/{session}:end"


def load_old_relabels(plan_path: Path) -> dict[tuple[str, str], str]:
    mapping: dict[tuple[str, str], str] = {}
    for row in read_csv(plan_path):
        key = (row["source"], row["endpoint_key"])
        label = row["corrected_label"].strip()
        if key in mapping and mapping[key] != label:
            raise ValueError(f"conflicting old relabel for {key}: {mapping[key]} vs {label}")
        mapping[key] = label
    return mapping


def load_new_relabels(plan_path: Path) -> dict[tuple[str, int], int]:
    mapping: dict[tuple[str, int], int] = {}
    for row in read_csv(plan_path):
        key = (row["session"], int(row["marker_id"]))
        point_id = int(row["corrected_point_id"])
        if key in mapping and mapping[key] != point_id:
            raise ValueError(f"conflicting new relabel for {key}: {mapping[key]} vs {point_id}")
        mapping[key] = point_id
    return mapping


def first_post_resume_sample_id(samples: list[conv.Sample], marker: dict[str, str]) -> int:
    arrival_id = int(marker["latest_sample_id"])
    resume_time_ns = int(marker["capture_resume_time_ns"])
    for sample in samples[arrival_id + 1 :]:
        if sample.image_receive_time_ns >= resume_time_ns:
            return sample.sample_id
    return arrival_id


def trajectory_metrics(samples: list[conv.Sample], start_id: int, end_id: int) -> dict[str, Any]:
    rows = samples[start_id : end_id + 1]
    if len(rows) < 2:
        return {
            "net_xy_m": 0.0,
            "path_xy_m": 0.0,
            "net_yaw_deg": 0.0,
            "total_abs_yaw_deg": 0.0,
            "num_raw_samples": len(rows),
        }
    path_xy = 0.0
    total_abs_yaw = 0.0
    for left, right in zip(rows, rows[1:]):
        path_xy += math.hypot(right.x - left.x, right.y - left.y)
        total_abs_yaw += abs(conv.wrap_to_pi(right.yaw - left.yaw))
    return {
        "net_xy_m": round(math.hypot(rows[-1].x - rows[0].x, rows[-1].y - rows[0].y), 6),
        "path_xy_m": round(path_xy, 6),
        "net_yaw_deg": round(math.degrees(conv.wrap_to_pi(rows[-1].yaw - rows[0].yaw)), 4),
        "total_abs_yaw_deg": round(math.degrees(total_abs_yaw), 4),
        "num_raw_samples": len(rows),
    }


def task_bucket(store: dict[tuple[str, str], dict[str, Any]], start: str, end: str) -> dict[str, Any]:
    return store.setdefault(
        (start, end),
        {
            "start_label": start,
            "end_label": end,
            "instruction": conv.make_instruction(start, end),
            "old_episodes": set(),
            "new_episodes": set(),
            "old_examples": 0,
            "new_examples": 0,
            "actions": Counter(),
        },
    )


def link_old_examples(
    old_root: Path,
    old_relabels: dict[tuple[str, str], str],
    output_train: Path,
    image_mode: str,
    tasks: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], Counter]:
    source_annotations = json.loads((old_root / "annotations.json").read_text(encoding="utf-8"))
    cleaned: list[dict[str, Any]] = []
    stats: Counter = Counter()

    def resolve_source_image(frame: str, source: str, session: str) -> Path:
        existing = old_root / "train" / frame
        if existing.is_file():
            return existing
        if source == "marked0703":
            raw = old_root.parent / "marked_capture" / session / "images" / Path(frame).name
            if raw.is_file():
                return raw
        raise FileNotFoundError(existing)

    merge_first = "20260703_153451_S18_M18_to_M19"
    merge_second = "20260703_153451_S19_M19_to_M20"
    merge_video_id = "marked0703/20260703_153451_S18_M18_to_M20"
    merge_history: list[str] = []
    for candidate in source_annotations:
        candidate_meta = candidate.get("meta", {})
        if candidate_meta.get("segment_id") == merge_first and action_kind(candidate) == "stop":
            merge_history = list(candidate.get("frames") or [])
            break
    if not merge_history:
        raise RuntimeError(f"could not find stop history for old merge segment {merge_first}")

    for index, original in enumerate(source_annotations):
        example = dict(original)
        meta = dict(original.get("meta", {}))
        source = str(meta.get("merged_source_prefix") or meta.get("source") or "unknown")
        inferred_start, inferred_end = old_endpoint_labels(original)
        start_key, end_key = old_keys(original, source)
        start_label = old_relabels.get((source, start_key), inferred_start)
        end_label = old_relabels.get((source, end_key), inferred_end)
        segment_id = str(meta.get("segment_id") or "")

        # M19 is a slightly mis-oriented intermediate observation of the
        # closed-door approach, while M20 is the actual close terminal frame.
        # Merge the two adjacent old segments, remove the premature M19 stop,
        # and retain all action supervision under one pillar -> closed-door
        # instruction and one continuous visual history.
        if segment_id == merge_first and action_kind(original) == "stop":
            continue
        source_frames = list(original["frames"])
        output_video_id = str(original.get("video_id", index))
        if segment_id in {merge_first, merge_second}:
            start_label = "pillar area"
            end_label = "closed door"
            start_key = "20260703_153451:M18"
            end_key = "20260703_153451:M20"
            output_video_id = merge_video_id
            meta["original_segment_id_before_merge"] = segment_id
            meta["segment_id"] = "20260703_153451_S18_M18_to_M20"
            meta["combined_from_segments"] = [merge_first, merge_second]
            if segment_id == merge_second:
                combined_history = list(merge_history)
                for frame in source_frames:
                    if frame not in combined_history:
                        combined_history.append(frame)
                source_frames = conv.uniform_context(combined_history, len(combined_history) - 1, 8)

        current_image_file = str(meta.get("current_image_file") or "")
        if current_image_file and source_frames and Path(source_frames[-1]).name != Path(current_image_file).name:
            session = str(meta.get("session") or "")
            current_frame = f"{source}/{session}/{Path(current_image_file).name}"
            resolve_source_image(current_frame, source, session)
            repaired_history = list(source_frames)
            if current_frame not in repaired_history:
                repaired_history.append(current_frame)
            source_frames = conv.uniform_context(repaired_history, len(repaired_history) - 1, 8)
            meta["repaired_current_frame_mismatch"] = True
        if start_label in {"unknown", "unknown place"} or end_label in {"unknown", "unknown place"}:
            raise ValueError(f"unresolved old labels at annotation {index}: {start_label!r} -> {end_label!r}")

        new_frames: list[str] = []
        session = str(meta.get("session") or "")
        for frame in source_frames:
            source_image = resolve_source_image(frame, source, session)
            destination_relative = f"old/{frame}"
            conv.copy_or_link(source_image, output_train / destination_relative, image_mode)
            new_frames.append(destination_relative)

        original_q = str(original.get("q", ""))
        example["frames"] = new_frames
        example["video_id"] = f"old/{output_video_id}"
        example["q"] = conv.make_instruction(start_label, end_label)
        meta.update(
            {
                "dataset_generation": "combined_cleaned_20260806",
                "combined_source": "old_cleaned",
                "segment_start_label": start_label,
                "segment_end_label": end_label,
                "old_start_key": start_key,
                "old_end_key": end_key,
            }
        )
        if original_q != example["q"]:
            meta["original_q_before_cleaning"] = original_q
        example["meta"] = meta
        cleaned.append(example)

        kind = action_kind(example)
        stats[kind] += 1
        bucket = task_bucket(tasks, start_label, end_label)
        bucket["old_episodes"].add(example["video_id"])
        bucket["old_examples"] += 1
        bucket["actions"][kind] += 1
    return cleaned, stats


def build_new_examples(
    new_root: Path,
    new_relabels: dict[tuple[str, int], int],
    output_train: Path,
    image_mode: str,
    tasks: dict[tuple[str, str], dict[str, Any]],
    max_atomic_steps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter]:
    args = argparse.Namespace(
        image_mode=image_mode,
        output_image_prefix="new",
        num_video_frames=8,
        atomic_forward_m=0.25,
        atomic_turn_deg=15.0,
        max_atomic_steps=max_atomic_steps,
        min_future_frames=2,
        max_search_frames=120,
        no_match_skip_frames=3,
        forward_tolerance_m=0.06,
        forward_lateral_tolerance_m=0.12,
        forward_yaw_tolerance_deg=10.0,
        turn_tolerance_deg=5.0,
        turn_forward_tolerance_m=0.10,
        turn_lateral_tolerance_m=0.12,
        long_action_bonus=0.0,
    )
    all_examples: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    stats: Counter = Counter()

    session_dirs = sorted(
        path for path in new_root.iterdir() if (path / "samples.csv").is_file() and (path / "markers.csv").is_file()
    )
    for session_dir in session_dirs:
        session = session_dir.name
        samples = conv.load_samples(session_dir)
        markers = read_csv(session_dir / "markers.csv")
        markers.sort(key=lambda row: int(row["latest_sample_id"]))

        for segment_index, (start_marker, end_marker) in enumerate(zip(markers, markers[1:]), 1):
            start_marker_id = int(start_marker["marker_id"])
            end_marker_id = int(end_marker["marker_id"])
            start_point_id = new_relabels[(session, start_marker_id)]
            end_point_id = new_relabels[(session, end_marker_id)]
            start_id = first_post_resume_sample_id(samples, start_marker)
            end_id = int(end_marker["latest_sample_id"])
            segment_id = f"{session}_S{segment_index:02d}_M{start_marker_id}_to_M{end_marker_id}"
            metrics = trajectory_metrics(samples, start_id, end_id) if end_id >= start_id else trajectory_metrics([], 0, -1)
            base_row: dict[str, Any] = {
                "segment_id": segment_id,
                "session": session,
                "start_marker_id": start_marker_id,
                "end_marker_id": end_marker_id,
                "start_point_id": start_point_id,
                "end_point_id": end_point_id,
                "start_label": POINT_LABELS[start_point_id],
                "end_label": POINT_LABELS[end_point_id],
                "start_sample_id": start_id,
                "end_sample_id": end_id,
                **metrics,
            }

            reason = ""
            if end_id <= start_id:
                reason = "empty_after_resume_boundary"
            elif start_point_id == end_point_id:
                reason = "same_point_full_rotation_without_grounded_visual_target"
            elif metrics["net_xy_m"] < 0.25 and abs(metrics["net_yaw_deg"]) < 15.0:
                reason = "below_minimum_navigation_motion"
            if reason:
                excluded_rows.append({**base_row, "reason": reason})
                continue

            start_sample = samples[start_id]
            end_sample = samples[end_id]
            segment = conv.Segment(
                segment_id=segment_id,
                session=session,
                start=conv.Endpoint(
                    key=f"{session}:M{start_marker_id}",
                    sample_id=start_id,
                    image_file=start_sample.image_file,
                    label=POINT_LABELS[start_point_id],
                    source=f"M{start_marker_id}:first_post_resume",
                ),
                end=conv.Endpoint(
                    key=f"{session}:M{end_marker_id}",
                    sample_id=end_id,
                    image_file=end_sample.image_file,
                    label=POINT_LABELS[end_point_id],
                    source=f"M{end_marker_id}:arrival",
                ),
            )
            examples, manifest = conv.build_segment_samples(session_dir, samples, segment, output_train, args)
            if not examples:
                excluded_rows.append({**base_row, "reason": "no_clean_atomic_action_extracted"})
                continue

            for example in examples:
                example["video_id"] = f"new/{example['video_id']}"
                meta = dict(example["meta"])
                meta.update(
                    {
                        "source": "manual_navila_capture",
                        "dataset_generation": "combined_cleaned_20260806",
                        "combined_source": "new_manual_capture",
                        "capture_start_boundary": "first_image_at_or_after_capture_resume_time_ns",
                        "start_point_id": start_point_id,
                        "end_point_id": end_point_id,
                    }
                )
                example["meta"] = meta
                kind = action_kind(example)
                stats[kind] += 1
                bucket = task_bucket(tasks, segment.start.label, segment.end.label)
                bucket["new_episodes"].add(example["video_id"])
                bucket["new_examples"] += 1
                bucket["actions"][kind] += 1
            all_examples.extend(examples)
            episode_rows.append(
                {
                    **base_row,
                    "instruction": manifest["instruction"],
                    "num_examples": manifest["num_examples"],
                    "num_action_examples": manifest["num_action_examples"],
                    "no_match_skips": manifest["no_match_skips"],
                    "action_stats": json.dumps(manifest["stats"], ensure_ascii=False, sort_keys=True),
                }
            )
    return all_examples, episode_rows, excluded_rows, stats


def task_rows(tasks: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, item in sorted(tasks.items()):
        actions = item["actions"]
        rows.append(
            {
                "start_label": item["start_label"],
                "end_label": item["end_label"],
                "instruction": item["instruction"],
                "old_episodes": len(item["old_episodes"]),
                "new_episodes": len(item["new_episodes"]),
                "total_episodes": len(item["old_episodes"]) + len(item["new_episodes"]),
                "old_examples": item["old_examples"],
                "new_examples": item["new_examples"],
                "total_examples": item["old_examples"] + item["new_examples"],
                "forward": actions["forward"],
                "turn_left": actions["turn_left"],
                "turn_right": actions["turn_right"],
                "stop": actions["stop"],
                "unknown": actions["unknown"],
            }
        )
    rows.sort(key=lambda row: (-int(row["total_examples"]), row["start_label"], row["end_label"]))
    return rows


def verify_dataset(root: Path, annotations: list[dict[str, Any]]) -> dict[str, Any]:
    allowed_actions = {"forward", "turn_left", "turn_right", "stop"}
    missing: list[str] = []
    decode_errors: list[dict[str, str]] = []
    current_frame_mismatches: list[dict[str, Any]] = []
    invalid_examples: list[dict[str, Any]] = []
    frame_paths: set[Path] = set()

    for index, example in enumerate(annotations):
        frames = example.get("frames") or []
        kind = action_kind(example)
        if not 1 <= len(frames) <= 8 or kind not in allowed_actions or not example.get("q"):
            invalid_examples.append({"index": index, "frames": len(frames), "action_kind": kind})
        for frame in frames:
            path = root / "train" / frame
            frame_paths.add(path)
            if not path.is_file():
                missing.append(str(path))
        meta = example.get("meta", {})
        current_image = str(meta.get("current_image_file") or "")
        if current_image and frames and Path(frames[-1]).name != Path(current_image).name:
            current_frame_mismatches.append(
                {"index": index, "latest_frame": frames[-1], "current_image_file": current_image}
            )

    for path in sorted(frame_paths):
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            decode_errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})

    report = {
        "passed": not missing and not decode_errors and not current_frame_mismatches and not invalid_examples,
        "num_annotations": len(annotations),
        "unique_referenced_images": len(frame_paths),
        "missing_images": missing,
        "decode_errors": decode_errors,
        "current_frame_mismatches": current_frame_mismatches,
        "invalid_examples": invalid_examples,
    }
    if not report["passed"]:
        raise RuntimeError(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def overview_markdown(summary: dict[str, Any], tasks: list[dict[str, Any]]) -> str:
    lines = [
        "# NaVILA RealNav Dog Combined Dataset Overview",
        "",
        "This dataset combines the reviewed old dog RealNav data with the 2026-08-05 manual capture.",
        "Raw source images and source annotations are not modified.",
        "",
        "## Dataset totals",
        "",
        f"- Old cleaned examples: {summary['old_examples']}",
        f"- New manual-capture examples: {summary['new_examples']}",
        f"- Total training examples: {summary['total_examples']}",
        f"- Included new navigation episodes: {summary['included_new_episodes']}",
        f"- Excluded raw segments: {summary['excluded_new_segments']}",
        "- Validation/test split: none; all valid navigation episodes are assigned to training.",
        "- Same-point rotations without a grounded target are retained only in the exclusion audit.",
        "",
        "## Canonical waypoints",
        "",
        "| Waypoint | Sources | Meaning | Terminal rule |",
        "|---|---|---|---|",
    ]
    for waypoint in WAYPOINTS:
        lines.append(
            f"| {waypoint['waypoint']} | {waypoint['sources']} | {waypoint['meaning_zh']} | {waypoint['terminal_rule']} |"
        )
    lines.extend(
        [
            "",
            "## Directed task counts",
            "",
            "| Start | End | Old eps | New eps | Total samples | Forward | Left | Right | Stop |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in tasks:
        lines.append(
            f"| {row['start_label']} | {row['end_label']} | {row['old_episodes']} | {row['new_episodes']} | "
            f"{row['total_examples']} | {row['forward']} | {row['turn_left']} | {row['turn_right']} | {row['stop']} |"
        )
    lines.extend(
        [
            "",
            "See `task_overview.csv`, `new_episodes.csv`, and `excluded_segments.csv` for machine-readable details.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--old-root",
        type=Path,
        default=repo_root / "dataset/data_dog/NaVILA-RealNav-Dog-Marked-Plus0629",
    )
    parser.add_argument("--new-root", type=Path, default=repo_root / "dataset/manual_navila_capture")
    parser.add_argument("--plan-root", type=Path, default=repo_root / "dataset/sum/relabel_plan_20260806")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "dataset/data_dog/NaVILA-RealNav-Dog-Combined-Cleaned-20260806",
    )
    parser.add_argument("--image-mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--max-atomic-steps", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists; pass --overwrite to rebuild: {args.output_root}")

    build_root = args.output_root.parent / f".{args.output_root.name}.building"
    if build_root.exists():
        shutil.rmtree(build_root)
    build_root.mkdir(parents=True)
    output_train = build_root / "train"
    output_train.mkdir()

    old_relabels = load_old_relabels(args.plan_root / "old_endpoint_relabel_plan.csv")
    new_relabels = load_new_relabels(args.plan_root / "new_marker_relabel_plan.csv")
    tasks: dict[tuple[str, str], dict[str, Any]] = {}

    old_examples, old_actions = link_old_examples(
        args.old_root, old_relabels, output_train, args.image_mode, tasks
    )
    new_examples, new_episodes, excluded, new_actions = build_new_examples(
        args.new_root,
        new_relabels,
        output_train,
        args.image_mode,
        tasks,
        args.max_atomic_steps,
    )
    annotations = old_examples + new_examples
    tasks_output = task_rows(tasks)

    (build_root / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (build_root / "canonical_waypoints.json").write_text(
        json.dumps(WAYPOINTS, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (build_root / "applied_old_endpoint_labels.json").write_text(
        json.dumps(
            {f"{source}|{key}": label for (source, key), label in sorted(old_relabels.items())},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (build_root / "applied_new_marker_points.json").write_text(
        json.dumps(
            {f"{session}|M{marker_id}": point_id for (session, marker_id), point_id in sorted(new_relabels.items())},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    task_fields = [
        "start_label", "end_label", "instruction", "old_episodes", "new_episodes", "total_episodes",
        "old_examples", "new_examples", "total_examples", "forward", "turn_left", "turn_right", "stop", "unknown",
    ]
    episode_fields = [
        "segment_id", "session", "start_marker_id", "end_marker_id", "start_point_id", "end_point_id",
        "start_label", "end_label", "start_sample_id", "end_sample_id", "num_raw_samples", "net_xy_m", "path_xy_m",
        "net_yaw_deg", "total_abs_yaw_deg", "instruction", "num_examples", "num_action_examples", "no_match_skips",
        "action_stats",
    ]
    excluded_fields = [
        "segment_id", "session", "start_marker_id", "end_marker_id", "start_point_id", "end_point_id",
        "start_label", "end_label", "start_sample_id", "end_sample_id", "num_raw_samples", "net_xy_m", "path_xy_m",
        "net_yaw_deg", "total_abs_yaw_deg", "reason",
    ]
    write_csv(build_root / "task_overview.csv", tasks_output, task_fields)
    write_csv(build_root / "new_episodes.csv", new_episodes, episode_fields)
    write_csv(build_root / "excluded_segments.csv", excluded, excluded_fields)

    summary = {
        "builder": Path(__file__).name,
        "old_root": str(args.old_root.resolve()),
        "new_root": str(args.new_root.resolve()),
        "review_plan_root": str(args.plan_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "image_mode": args.image_mode,
        "split_policy": "all valid episodes are training data; no validation/test split",
        "atomic_forward_m": 0.25,
        "atomic_turn_deg": 15.0,
        "max_atomic_steps_for_new_data": args.max_atomic_steps,
        "old_examples": len(old_examples),
        "new_examples": len(new_examples),
        "total_examples": len(annotations),
        "included_new_episodes": len(new_episodes),
        "excluded_new_segments": len(excluded),
        "old_action_stats": dict(old_actions),
        "new_action_stats": dict(new_actions),
        "total_action_stats": dict(old_actions + new_actions),
        "num_directed_tasks": len(tasks_output),
        "source_data_modified": False,
    }
    integrity = verify_dataset(build_root, annotations)
    summary["integrity"] = integrity
    (build_root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (build_root / "DATASET_OVERVIEW.md").write_text(
        overview_markdown(summary, tasks_output), encoding="utf-8"
    )

    if args.output_root.exists():
        shutil.rmtree(args.output_root)
    build_root.rename(args.output_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
