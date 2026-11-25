#!/usr/bin/env python3
"""Append the reviewed 2026-08-13 capture to the cleaned 2026-08-06 dataset.

The 2026-08-06 dataset is treated as an immutable, already-reviewed base.  New
images are materialized as symlinks by default.  M135 and M148 are role-aware:
their recorded arrival frame is P1, while capture resumes from P2; therefore
they are P1 when used as an endpoint and P2 when used as the next start point.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import build_navila_dog_combined_20260806 as base
import convert_marked_capture_to_navila_vlnce_dog as conv


POINT_LABELS = base.POINT_LABELS
ROLE_OVERRIDES = {
    135: {"arrival_point_id": 1, "post_resume_start_point_id": 2},
    148: {"arrival_point_id": 1, "post_resume_start_point_id": 2},
}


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
    return base.action_kind(example)


def marker_point(marker: dict[str, str], role: str) -> int:
    marker_id = int(marker["marker_id"])
    entered = int(marker["point_id"])
    override = ROLE_OVERRIDES.get(marker_id)
    if not override:
        return entered
    if role == "arrival":
        return int(override["arrival_point_id"])
    if role == "post_resume_start":
        return int(override["post_resume_start_point_id"])
    raise ValueError(f"unsupported marker role: {role}")


def converter_args(image_mode: str, max_atomic_steps: int) -> argparse.Namespace:
    return argparse.Namespace(
        image_mode=image_mode,
        output_image_prefix="new0813",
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


def import_base_dataset(
    base_root: Path,
    output_train: Path,
    image_mode: str,
) -> list[dict[str, Any]]:
    annotations = json.loads((base_root / "annotations.json").read_text(encoding="utf-8"))
    for frame in sorted({frame for example in annotations for frame in example["frames"]}):
        source = base_root / "train" / frame
        if not source.is_file():
            raise FileNotFoundError(source)
        conv.copy_or_link(source, output_train / frame, image_mode)
    return annotations


def build_new_examples(
    new_root: Path,
    output_train: Path,
    image_mode: str,
    max_atomic_steps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter]:
    args = converter_args(image_mode, max_atomic_steps)
    examples_out: list[dict[str, Any]] = []
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    stats: Counter = Counter()

    session_dirs = sorted(
        path for path in new_root.iterdir()
        if (path / "samples.csv").is_file() and (path / "markers.csv").is_file()
    )
    if not session_dirs:
        raise FileNotFoundError(f"no capture sessions under {new_root}")

    for session_dir in session_dirs:
        session = session_dir.name
        samples = conv.load_samples(session_dir)
        markers = read_csv(session_dir / "markers.csv")
        markers.sort(key=lambda row: int(row["latest_sample_id"]))

        for segment_index, (start_marker, end_marker) in enumerate(zip(markers, markers[1:]), 1):
            start_marker_id = int(start_marker["marker_id"])
            end_marker_id = int(end_marker["marker_id"])
            entered_start = int(start_marker["point_id"])
            entered_end = int(end_marker["point_id"])
            start_point_id = marker_point(start_marker, "post_resume_start")
            end_point_id = marker_point(end_marker, "arrival")
            start_id = base.first_post_resume_sample_id(samples, start_marker)
            end_id = int(end_marker["latest_sample_id"])
            segment_id = f"{session}_S{segment_index:03d}_M{start_marker_id}_to_M{end_marker_id}"
            metrics = (
                base.trajectory_metrics(samples, start_id, end_id)
                if end_id >= start_id
                else base.trajectory_metrics([], 0, -1)
            )
            row: dict[str, Any] = {
                "segment_id": segment_id,
                "session": session,
                "start_marker_id": start_marker_id,
                "end_marker_id": end_marker_id,
                "entered_start_point_id": entered_start,
                "entered_end_point_id": entered_end,
                "start_point_id": start_point_id,
                "end_point_id": end_point_id,
                "start_label": POINT_LABELS[start_point_id],
                "end_label": POINT_LABELS[end_point_id],
                "start_sample_id": start_id,
                "end_sample_id": end_id,
                "role_specific_start": start_marker_id in ROLE_OVERRIDES,
                "role_specific_end": end_marker_id in ROLE_OVERRIDES,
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
                excluded.append({**row, "reason": reason})
                continue

            segment = conv.Segment(
                segment_id=segment_id,
                session=session,
                start=conv.Endpoint(
                    key=f"{session}:M{start_marker_id}:post_resume",
                    sample_id=start_id,
                    image_file=samples[start_id].image_file,
                    label=POINT_LABELS[start_point_id],
                    source=f"M{start_marker_id}:first_post_resume",
                ),
                end=conv.Endpoint(
                    key=f"{session}:M{end_marker_id}:arrival",
                    sample_id=end_id,
                    image_file=samples[end_id].image_file,
                    label=POINT_LABELS[end_point_id],
                    source=f"M{end_marker_id}:arrival",
                ),
            )
            segment_examples, manifest = conv.build_segment_samples(
                session_dir, samples, segment, output_train, args
            )
            if not segment_examples:
                excluded.append({**row, "reason": "no_clean_atomic_action_extracted"})
                continue

            for example in segment_examples:
                example["video_id"] = f"new0813/{example['video_id']}"
                meta = dict(example["meta"])
                meta.update(
                    {
                        "source": "manual_navila_capture_20260813",
                        "dataset_generation": "combined_cleaned_20260813",
                        "combined_source": "new_manual_capture_20260813",
                        "capture_start_boundary": "first_image_at_or_after_capture_resume_time_ns",
                        "entered_start_point_id": entered_start,
                        "entered_end_point_id": entered_end,
                        "start_point_id": start_point_id,
                        "end_point_id": end_point_id,
                        "role_specific_endpoint_labels": (
                            start_marker_id in ROLE_OVERRIDES or end_marker_id in ROLE_OVERRIDES
                        ),
                    }
                )
                example["meta"] = meta
                stats[action_kind(example)] += 1
            examples_out.extend(segment_examples)
            included.append(
                {
                    **row,
                    "instruction": manifest["instruction"],
                    "num_examples": manifest["num_examples"],
                    "num_action_examples": manifest["num_action_examples"],
                    "no_match_skips": manifest["no_match_skips"],
                    "action_stats": json.dumps(manifest["stats"], ensure_ascii=False, sort_keys=True),
                }
            )
    return examples_out, included, excluded, stats


def task_overview(annotations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "base_episodes": set(), "new0813_episodes": set(),
            "base_examples": 0, "new0813_examples": 0, "actions": Counter(),
        }
    )
    for example in annotations:
        meta = example.get("meta", {})
        start = str(meta.get("segment_start_label") or "unknown")
        end = str(meta.get("segment_end_label") or "unknown")
        bucket = buckets[(start, end)]
        is_new = str(example.get("video_id", "")).startswith("new0813/")
        source = "new0813" if is_new else "base"
        bucket[f"{source}_episodes"].add(example["video_id"])
        bucket[f"{source}_examples"] += 1
        bucket["actions"][action_kind(example)] += 1

    rows: list[dict[str, Any]] = []
    for (start, end), bucket in buckets.items():
        actions = bucket["actions"]
        rows.append(
            {
                "start_label": start,
                "end_label": end,
                "instruction": conv.make_instruction(start, end),
                "base_episodes": len(bucket["base_episodes"]),
                "new0813_episodes": len(bucket["new0813_episodes"]),
                "total_episodes": len(bucket["base_episodes"]) + len(bucket["new0813_episodes"]),
                "base_examples": bucket["base_examples"],
                "new0813_examples": bucket["new0813_examples"],
                "total_examples": bucket["base_examples"] + bucket["new0813_examples"],
                "forward": actions["forward"],
                "turn_left": actions["turn_left"],
                "turn_right": actions["turn_right"],
                "stop": actions["stop"],
            }
        )
    rows.sort(key=lambda item: (-item["total_examples"], item["start_label"], item["end_label"]))
    return rows


def write_overview(path: Path, summary: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
    lines = [
        "# NaVILA RealNav Dog Combined Dataset (2026-08-13)", "",
        "This dataset preserves the reviewed 2026-08-06 two-source dataset and appends the reviewed 2026-08-13 capture.",
        "Raw sources are immutable; training images are symlinked by default.", "",
        "## Totals", "",
        f"- Previous cleaned examples (old + 0805): {summary['base_examples']}",
        f"- New 0813 examples: {summary['new0813_examples']}",
        f"- Total examples: {summary['total_examples']}",
        f"- Included 0813 episodes: {summary['included_new0813_episodes']}",
        f"- Excluded 0813 segments: {summary['excluded_new0813_segments']}",
        "- Validation/test split: none.",
        "- M135 and M148 are labeled P1 as arrivals and P2 as post-resume starts.", "",
        "## Directed tasks", "",
        "| Start | End | Base eps | 0813 eps | Samples | Forward | Left | Right | Stop |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in tasks:
        lines.append(
            f"| {row['start_label']} | {row['end_label']} | {row['base_episodes']} | "
            f"{row['new0813_episodes']} | {row['total_examples']} | {row['forward']} | "
            f"{row['turn_left']} | {row['turn_right']} | {row['stop']} |"
        )
    lines.extend(["", "See the CSV and JSON manifests beside this file for full details.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-root", type=Path,
        default=repo_root / "dataset/data_dog/NaVILA-RealNav-Dog-Combined-Cleaned-20260806",
    )
    parser.add_argument(
        "--new-root", type=Path,
        default=repo_root / "dataset/manual_navila_capture_20260813",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=repo_root / "dataset/data_dog/NaVILA-RealNav-Dog-Combined-Cleaned-20260813",
    )
    parser.add_argument("--image-mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--max-atomic-steps", type=int, choices=[1, 2, 3], default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output_root}")
    build_root = args.output_root.parent / f".{args.output_root.name}.building"
    if build_root.exists():
        raise FileExistsError(f"stale build directory exists; inspect it first: {build_root}")
    build_root.mkdir(parents=True)
    output_train = build_root / "train"
    output_train.mkdir()

    base_examples = import_base_dataset(args.base_root, output_train, args.image_mode)
    new_examples, included, excluded, new_stats = build_new_examples(
        args.new_root, output_train, args.image_mode, args.max_atomic_steps
    )
    annotations = base_examples + new_examples

    # Regression and role-boundary gates before publishing the dataset.
    if annotations[: len(base_examples)] != base_examples:
        raise RuntimeError("the reviewed 20260806 annotation prefix changed")
    required = {
        "M134_to_M135": ("curtain", "wall-side starting point"),
        "M135_to_M136": ("curtain", "wall-side starting point"),
        "M147_to_M148": ("curtain", "wall-side starting point"),
        "M148_to_M149": ("curtain", "wall-side starting point"),
    }
    for fragment, expected in required.items():
        matches = [row for row in included if fragment in row["segment_id"]]
        if len(matches) != 1 or (matches[0]["start_label"], matches[0]["end_label"]) != expected:
            raise RuntimeError(f"role-specific gate failed for {fragment}: {matches}")
    for fragment in ("M93_to_M94", "M108_to_M109", "M111_to_M112"):
        matches = [row for row in excluded if fragment in row["segment_id"]]
        if len(matches) != 1 or matches[0]["reason"] != "same_point_full_rotation_without_grounded_visual_target":
            raise RuntimeError(f"same-point rotation exclusion gate failed for {fragment}: {matches}")

    tasks = task_overview(annotations)
    (build_root / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (build_root / "canonical_waypoints.json").write_text(
        json.dumps(base.WAYPOINTS, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (build_root / "role_specific_marker_labels.json").write_text(
        json.dumps(
            {
                "session": "20260813_132758",
                "policy": "arrival endpoint and post-resume start may have different physical labels",
                "markers": {f"M{k}": v for k, v in ROLE_OVERRIDES.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    common_fields = [
        "segment_id", "session", "start_marker_id", "end_marker_id",
        "entered_start_point_id", "entered_end_point_id", "start_point_id", "end_point_id",
        "start_label", "end_label", "start_sample_id", "end_sample_id",
        "role_specific_start", "role_specific_end", "num_raw_samples", "net_xy_m", "path_xy_m",
        "net_yaw_deg", "total_abs_yaw_deg",
    ]
    write_csv(
        build_root / "new0813_episodes.csv", included,
        common_fields + ["instruction", "num_examples", "num_action_examples", "no_match_skips", "action_stats"],
    )
    write_csv(build_root / "excluded_new0813_segments.csv", excluded, common_fields + ["reason"])
    write_csv(
        build_root / "task_overview.csv", tasks,
        [
            "start_label", "end_label", "instruction", "base_episodes", "new0813_episodes",
            "total_episodes", "base_examples", "new0813_examples", "total_examples",
            "forward", "turn_left", "turn_right", "stop",
        ],
    )

    summary = {
        "builder": Path(__file__).name,
        "base_root": str(args.base_root.resolve()),
        "new0813_root": str(args.new_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "image_mode": args.image_mode,
        "split_policy": "all valid episodes are training data; no validation/test split",
        "atomic_forward_m": 0.25,
        "atomic_turn_deg": 15.0,
        "max_atomic_steps_for_new_data": args.max_atomic_steps,
        "base_examples": len(base_examples),
        "new0813_examples": len(new_examples),
        "total_examples": len(annotations),
        "included_new0813_episodes": len(included),
        "excluded_new0813_segments": len(excluded),
        "new0813_action_stats": dict(new_stats),
        "num_directed_tasks": len(tasks),
        "role_specific_markers": [135, 148],
        "source_data_modified": False,
    }
    summary["integrity"] = base.verify_dataset(build_root, annotations)
    (build_root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_overview(build_root / "DATASET_OVERVIEW.md", summary, tasks)

    build_root.rename(args.output_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
