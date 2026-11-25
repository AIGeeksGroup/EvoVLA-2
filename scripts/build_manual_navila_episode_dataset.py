#!/usr/bin/env python3
"""Build an episode-structured NaVILA dataset from a clean manual capture.

The capture is treated as semantically clean: every ``point_id`` in
``markers.csv`` is trusted.  Adjacent marker pairs define episodes.  Dense
10 Hz poses are converted into the same 8-frame, 0.25 m / 15 degree atomic
action supervision used by the reviewed combined RealNav Dog dataset.

The output is directly trainable with ``REALNAV_DATA_ROOT=<output-root>`` and
stores every episode in ``train/manual_clean/<episode>/`` with physical image
copies by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import build_navila_dog_combined_20260806 as base
import convert_marked_capture_to_navila_vlnce_dog as conv


DEFAULT_POINT_LABELS = {
    1: "wall-side starting point",
    2: "curtain",
    3: "wall-end area",
    4: "open door",
    5: "inside the room",
    6: "pillar area",
    7: "cabinet",
    8: "glass door",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_slug(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_.")
    return value or "episode"


def load_point_labels(path: Path | None) -> dict[int, str]:
    if path is None:
        return dict(DEFAULT_POINT_LABELS)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("--point-labels-json must contain a JSON object: point_id -> label")
    labels = {int(key): str(value).strip() for key, value in data.items() if str(value).strip()}
    if not labels:
        raise ValueError("--point-labels-json did not contain any usable labels")
    return labels


def converter_args(image_mode: str, output_image_prefix: str) -> argparse.Namespace:
    return argparse.Namespace(
        image_mode=image_mode,
        output_image_prefix=output_image_prefix,
        num_video_frames=8,
        atomic_forward_m=0.25,
        atomic_turn_deg=15.0,
        max_atomic_steps=1,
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


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=repo / "dataset/manual_navila_capture_20260813",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo / "dataset/data_dog/NaVILA-RealNav-Dog-Manual-Episode-Structured-20260813",
    )
    parser.add_argument(
        "--point-labels-json",
        type=Path,
        help="Optional JSON mapping point IDs to canonical English labels.",
    )
    parser.add_argument("--image-mode", choices=["copy", "symlink"], default="copy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    labels = load_point_labels(args.point_labels_json)

    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_root}")
    build_root = output_root.parent / f".{output_root.name}.building"
    if build_root.exists():
        raise FileExistsError(f"stale build directory exists; inspect it first: {build_root}")

    session_dirs = sorted(
        path
        for path in input_root.iterdir()
        if path.is_dir() and (path / "samples.csv").is_file() and (path / "markers.csv").is_file()
    )
    if not session_dirs:
        raise FileNotFoundError(f"no sessions with samples.csv + markers.csv under {input_root}")

    build_root.mkdir(parents=True)
    output_train = build_root / "train"
    output_train.mkdir()

    all_examples: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    task_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"episodes": set(), "samples": 0, "actions": Counter()}
    )
    total_candidate_segments = 0
    episode_counter = 0

    for session_dir in session_dirs:
        session = session_dir.name
        samples = conv.load_samples(session_dir)
        markers = read_csv(session_dir / "markers.csv")
        markers.sort(key=lambda row: int(row["latest_sample_id"]))

        for segment_index, (start_marker, end_marker) in enumerate(zip(markers, markers[1:]), 1):
            total_candidate_segments += 1
            start_marker_id = int(start_marker["marker_id"])
            end_marker_id = int(end_marker["marker_id"])
            start_point_id = int(start_marker["point_id"])
            end_point_id = int(end_marker["point_id"])
            if start_point_id not in labels or end_point_id not in labels:
                missing = start_point_id if start_point_id not in labels else end_point_id
                raise KeyError(f"{session}: point_id {missing} has no canonical label")

            start_id = base.first_post_resume_sample_id(samples, start_marker)
            end_id = int(end_marker["latest_sample_id"])
            source_segment_id = (
                f"{session}_S{segment_index:03d}_M{start_marker_id}_to_M{end_marker_id}"
            )
            metrics = (
                base.trajectory_metrics(samples, start_id, end_id)
                if end_id >= start_id
                else base.trajectory_metrics([], 0, -1)
            )
            base_row: dict[str, Any] = {
                "source_segment_id": source_segment_id,
                "session": session,
                "start_marker_id": start_marker_id,
                "end_marker_id": end_marker_id,
                "start_point_id": start_point_id,
                "end_point_id": end_point_id,
                "start_label": labels[start_point_id],
                "end_label": labels[end_point_id],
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

            episode_counter += 1
            episode_slug = f"E{episode_counter:04d}_{safe_slug(source_segment_id)}"
            video_id = f"manual_clean/{episode_slug}"
            start_sample = samples[start_id]
            end_sample = samples[end_id]
            segment = conv.Segment(
                segment_id=source_segment_id,
                session=session,
                start=conv.Endpoint(
                    key=f"{session}:M{start_marker_id}",
                    sample_id=start_id,
                    image_file=start_sample.image_file,
                    label=labels[start_point_id],
                    source=f"M{start_marker_id}:first_post_resume",
                ),
                end=conv.Endpoint(
                    key=f"{session}:M{end_marker_id}",
                    sample_id=end_id,
                    image_file=end_sample.image_file,
                    label=labels[end_point_id],
                    source=f"M{end_marker_id}:arrival",
                ),
            )
            conv_args = converter_args(args.image_mode, f"{video_id}/images")
            examples, manifest = conv.build_segment_samples(
                session_dir, samples, segment, output_train, conv_args
            )
            if not examples:
                excluded_rows.append({**base_row, "reason": "no_clean_atomic_action_extracted"})
                episode_dir = output_train / video_id
                if episode_dir.exists():
                    shutil.rmtree(episode_dir)
                episode_counter -= 1
                continue

            actions: Counter[str] = Counter()
            for example in examples:
                example["video_id"] = video_id
                meta = dict(example.get("meta") or {})
                meta.update(
                    {
                        "source": "manual_navila_capture_clean",
                        "dataset_generation": "manual_episode_structured",
                        "episode_structured_dataset": True,
                        "episode_subset": "manual_clean",
                        "episode_directory": video_id,
                        "original_video_id_before_episode_structure": source_segment_id,
                        "capture_start_boundary": "first_image_at_or_after_capture_resume_time_ns",
                        "start_point_id": start_point_id,
                        "end_point_id": end_point_id,
                    }
                )
                example["meta"] = meta
                actions[base.action_kind(example)] += 1

            episode_dir = output_train / video_id
            episode_manifest = {
                **base_row,
                "episode_id": video_id,
                "instruction": manifest["instruction"],
                "num_examples": len(examples),
                "num_action_examples": manifest["num_action_examples"],
                "no_match_skips": manifest["no_match_skips"],
                "action_stats": dict(actions),
                "point_ids_trusted_without_relabel": True,
                "image_mode": args.image_mode,
            }
            (episode_dir / "annotations.json").write_text(
                json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            (episode_dir / "episode_manifest.json").write_text(
                json.dumps(episode_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            all_examples.extend(examples)
            episode_rows.append(
                {
                    **episode_manifest,
                    "action_stats": json.dumps(dict(actions), sort_keys=True),
                }
            )
            task = task_stats[(labels[start_point_id], labels[end_point_id])]
            task["episodes"].add(video_id)
            task["samples"] += len(examples)
            task["actions"].update(actions)

    if not all_examples:
        raise RuntimeError("no clean NaVILA examples were generated")

    (build_root / "annotations.json").write_text(
        json.dumps(all_examples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (build_root / "canonical_point_labels.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    episode_fields = [
        "episode_id", "source_segment_id", "session", "start_marker_id", "end_marker_id",
        "start_point_id", "end_point_id", "start_label", "end_label", "start_sample_id",
        "end_sample_id", "num_raw_samples", "net_xy_m", "path_xy_m", "net_yaw_deg",
        "total_abs_yaw_deg", "instruction", "num_examples", "num_action_examples",
        "no_match_skips", "action_stats", "point_ids_trusted_without_relabel", "image_mode",
    ]
    write_csv(build_root / "episodes.csv", episode_rows, episode_fields)
    excluded_fields = [
        "source_segment_id", "session", "start_marker_id", "end_marker_id", "start_point_id",
        "end_point_id", "start_label", "end_label", "start_sample_id", "end_sample_id",
        "num_raw_samples", "net_xy_m", "path_xy_m", "net_yaw_deg", "total_abs_yaw_deg", "reason",
    ]
    write_csv(build_root / "excluded_segments.csv", excluded_rows, excluded_fields)

    task_rows: list[dict[str, Any]] = []
    for (start_label, end_label), item in task_stats.items():
        task_rows.append(
            {
                "start_label": start_label,
                "end_label": end_label,
                "instruction": conv.make_instruction(start_label, end_label),
                "episodes": len(item["episodes"]),
                "samples": item["samples"],
                "forward": item["actions"]["forward"],
                "turn_left": item["actions"]["turn_left"],
                "turn_right": item["actions"]["turn_right"],
                "stop": item["actions"]["stop"],
            }
        )
    task_rows.sort(key=lambda row: (-row["samples"], row["start_label"], row["end_label"]))
    write_csv(
        build_root / "task_overview.csv",
        task_rows,
        ["start_label", "end_label", "instruction", "episodes", "samples", "forward", "turn_left", "turn_right", "stop"],
    )

    integrity = base.verify_dataset(build_root, all_examples)
    wrong_episode_paths = [
        {"index": index, "video_id": example["video_id"], "frame": frame}
        for index, example in enumerate(all_examples)
        for frame in example["frames"]
        if not str(frame).startswith(str(example["video_id"]) + "/images/")
    ]
    if wrong_episode_paths:
        raise RuntimeError(f"frames escaped their episode directory: {wrong_episode_paths[:10]}")

    summary = {
        "builder": Path(__file__).name,
        "input_root": str(input_root),
        "output_root": str(output_root),
        "raw_source_modified": False,
        "point_id_policy": "trust markers.csv point_id without manual relabel rules",
        "split_policy": "all valid episodes are training data; no validation/test split",
        "image_mode": args.image_mode,
        "history_frames": 8,
        "atomic_forward_m": 0.25,
        "atomic_turn_deg": 15.0,
        "max_atomic_steps": 1,
        "sessions": len(session_dirs),
        "candidate_segments": total_candidate_segments,
        "included_episodes": len(episode_rows),
        "excluded_segments": len(excluded_rows),
        "tasks": len(task_rows),
        "samples": len(all_examples),
        "actions": dict(Counter(base.action_kind(item) for item in all_examples)),
        "integrity": {**integrity, "episode_path_errors": wrong_episode_paths},
    }
    (build_root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    overview = [
        "# Clean manual capture to episode-structured NaVILA dataset",
        "",
        f"- Input: `{input_root}`",
        f"- Sessions: {len(session_dirs)}",
        f"- Included episodes: {len(episode_rows)}",
        f"- Excluded segments: {len(excluded_rows)}",
        f"- Training samples: {len(all_examples)}",
        f"- Integrity passed: {integrity['passed']}",
        "",
        "Each episode is stored under `train/manual_clean/<episode>/` with its images, annotations and manifest.",
        "The root `annotations.json` + `train/` is the model-training input contract.",
        "Marker point IDs are trusted; this builder intentionally contains no session-specific correction table.",
        "Same-point rotation episodes are excluded because they do not contain a grounded visual target label.",
        "",
    ]
    (build_root / "DATASET_OVERVIEW.md").write_text("\n".join(overview), encoding="utf-8")

    build_root.rename(output_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
