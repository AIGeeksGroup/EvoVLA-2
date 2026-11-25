#!/usr/bin/env python3
"""Repack a converted NaVILA dataset into physical, episode-isolated folders.

The source dataset remains immutable.  The output keeps the global NaVILA
``annotations.json`` + ``train/`` contract, while every video/episode receives
its own directory containing images, annotations and an inspection manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


SUBSET_BY_PREFIX = {
    "old/": "old_cleaned",
    "new/": "manual_20260805",
    "new0813/": "manual_20260813",
}


def action_kind(example: dict[str, Any]) -> str:
    kind = str((example.get("meta") or {}).get("action_kind") or "")
    if kind:
        return kind
    answer = str(example.get("a", "")).lower()
    if "move forward" in answer:
        return "forward"
    if "turn left" in answer:
        return "turn_left"
    if "turn right" in answer:
        return "turn_right"
    if "stop" in answer:
        return "stop"
    return "unknown"


def subset_name(video_id: str) -> str:
    for prefix, subset in sorted(SUBSET_BY_PREFIX.items(), key=lambda item: -len(item[0])):
        if video_id.startswith(prefix):
            return subset
    raise ValueError(f"unrecognized source prefix in video_id: {video_id}")


def safe_slug(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_.")
    return value or "episode"


def materialize(source: Path, destination: Path, mode: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.stat().st_size != source.stat().st_size:
            raise RuntimeError(f"destination collision: {destination}")
        return
    if mode == "copy":
        shutil.copy2(source.resolve(), destination)
    elif mode == "hardlink":
        destination.hardlink_to(source.resolve())
    else:
        destination.symlink_to(source.resolve())


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def verify(root: Path, annotations: list[dict[str, Any]], image_mode: str) -> dict[str, Any]:
    missing: list[str] = []
    bad_episode_paths: list[dict[str, Any]] = []
    decode_errors: list[dict[str, str]] = []
    referenced: set[Path] = set()
    for index, example in enumerate(annotations):
        video_id = str(example["video_id"])
        frames = example.get("frames") or []
        if not frames or len(frames) > 8:
            bad_episode_paths.append({"index": index, "reason": "invalid_frame_count", "count": len(frames)})
        for frame in frames:
            if not str(frame).startswith(video_id + "/images/"):
                bad_episode_paths.append({"index": index, "video_id": video_id, "frame": frame})
            path = root / "train" / frame
            referenced.add(path)
            if not path.is_file():
                missing.append(str(path))
            elif image_mode == "copy" and path.is_symlink():
                bad_episode_paths.append({"index": index, "reason": "copy_mode_contains_symlink", "frame": frame})

    for path in sorted(referenced):
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            decode_errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
    report = {
        "passed": not missing and not bad_episode_paths and not decode_errors,
        "num_annotations": len(annotations),
        "num_episodes": len({str(item["video_id"]) for item in annotations}),
        "unique_referenced_images": len(referenced),
        "missing_images": missing,
        "bad_episode_paths": bad_episode_paths,
        "decode_errors": decode_errors,
    }
    if not report["passed"]:
        raise RuntimeError(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=repo / "dataset/data_dog/NaVILA-RealNav-Dog-Combined-Cleaned-20260813",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo / "dataset/data_dog/NaVILA-RealNav-Dog-Episode-Structured-Cleaned-20260818",
    )
    parser.add_argument("--image-mode", choices=["copy", "hardlink", "symlink"], default="copy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_root}")
    build_root = output_root.parent / f".{output_root.name}.building"
    if build_root.exists():
        raise FileExistsError(f"stale build directory exists; inspect it first: {build_root}")
    build_root.mkdir(parents=True)
    (build_root / "train").mkdir()

    source_annotations = json.loads((source_root / "annotations.json").read_text(encoding="utf-8"))
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, example in enumerate(source_annotations):
        grouped[str(example["video_id"])].append((index, example))

    subset_counters: Counter = Counter()
    video_mapping: dict[str, str] = {}
    for original_video_id in grouped:
        subset = subset_name(original_video_id)
        subset_counters[subset] += 1
        leaf = safe_slug(original_video_id.rsplit("/", 1)[-1])
        video_mapping[original_video_id] = f"{subset}/E{subset_counters[subset]:04d}_{leaf}"

    output_annotations: list[dict[str, Any] | None] = [None] * len(source_annotations)
    episode_rows: list[dict[str, Any]] = []
    subset_annotations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"episodes": set(), "samples": 0, "actions": Counter(), "subsets": Counter()}
    )

    for original_video_id, indexed_examples in grouped.items():
        new_video_id = video_mapping[original_video_id]
        subset = new_video_id.split("/", 1)[0]
        episode_dir = build_root / "train" / new_video_id
        images_dir = episode_dir / "images"
        images_dir.mkdir(parents=True)
        frame_mapping: dict[str, str] = {}
        episode_annotations: list[dict[str, Any]] = []

        for source_index, original in indexed_examples:
            example = dict(original)
            meta = dict(original.get("meta") or {})
            new_frames: list[str] = []
            for frame in original.get("frames") or []:
                if frame not in frame_mapping:
                    source_path = source_root / "train" / frame
                    basename = Path(frame).name
                    destination = images_dir / basename
                    if destination.exists() and destination.stat().st_size != source_path.stat().st_size:
                        basename = f"{len(frame_mapping):06d}_{basename}"
                        destination = images_dir / basename
                    materialize(source_path, destination, args.image_mode)
                    frame_mapping[frame] = f"{new_video_id}/images/{basename}"
                new_frames.append(frame_mapping[frame])

            example["video_id"] = new_video_id
            example["frames"] = new_frames
            meta.update(
                {
                    "episode_structured_dataset": True,
                    "episode_subset": subset,
                    "episode_directory": new_video_id,
                    "original_video_id_before_episode_restructure": original_video_id,
                }
            )
            example["meta"] = meta
            output_annotations[source_index] = example
            episode_annotations.append(example)
            subset_annotations[subset].append(example)

        first = episode_annotations[0]
        first_meta = first.get("meta") or {}
        start_label = str(first_meta.get("segment_start_label") or "unknown")
        end_label = str(first_meta.get("segment_end_label") or "unknown")
        actions = Counter(action_kind(item) for item in episode_annotations)
        manifest = {
            "episode_id": new_video_id,
            "subset": subset,
            "original_video_id": original_video_id,
            "instruction": first.get("q"),
            "start_label": start_label,
            "end_label": end_label,
            "num_samples": len(episode_annotations),
            "num_unique_images": len(frame_mapping),
            "action_stats": dict(actions),
            "image_mode": args.image_mode,
            "source_frames": frame_mapping,
        }
        (episode_dir / "annotations.json").write_text(
            json.dumps(episode_annotations, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (episode_dir / "episode_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        episode_rows.append({
            key: value if key != "action_stats" else json.dumps(value, sort_keys=True)
            for key, value in manifest.items() if key != "source_frames"
        })
        task = task_stats[(start_label, end_label)]
        task["episodes"].add(new_video_id)
        task["samples"] += len(episode_annotations)
        task["actions"].update(actions)
        task["subsets"][subset] += 1

    annotations = [item for item in output_annotations if item is not None]
    if len(annotations) != len(source_annotations):
        raise RuntimeError("annotation reorder/repack lost records")
    (build_root / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    subsets_root = build_root / "subsets"
    subsets_root.mkdir()
    for subset, records in sorted(subset_annotations.items()):
        subset_root = subsets_root / subset
        subset_root.mkdir()
        (subset_root / "annotations.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (subset_root / "train").symlink_to(Path("../../train"))

    episode_fields = [
        "episode_id", "subset", "original_video_id", "instruction", "start_label", "end_label",
        "num_samples", "num_unique_images", "action_stats", "image_mode",
    ]
    write_csv(build_root / "episodes.csv", episode_rows, episode_fields)

    task_rows: list[dict[str, Any]] = []
    for (start, end), item in task_stats.items():
        old_episodes = item["subsets"]["old_cleaned"]
        manual_0805_episodes = item["subsets"]["manual_20260805"]
        manual_0813_episodes = item["subsets"]["manual_20260813"]
        task_rows.append(
            {
                "start_label": start,
                "end_label": end,
                "episodes": len(item["episodes"]),
                "old_cleaned_episodes": old_episodes,
                "manual_20260805_episodes": manual_0805_episodes,
                "base_episodes": old_episodes + manual_0805_episodes,
                "manual_20260813_episodes": manual_0813_episodes,
                "samples": item["samples"],
                "forward": item["actions"]["forward"],
                "turn_left": item["actions"]["turn_left"],
                "turn_right": item["actions"]["turn_right"],
                "stop": item["actions"]["stop"],
                "subset_episode_counts": json.dumps(item["subsets"], sort_keys=True),
            }
        )
    task_rows.sort(key=lambda row: (-row["samples"], row["start_label"], row["end_label"]))
    write_csv(
        build_root / "task_overview.csv", task_rows,
        [
            "start_label", "end_label", "old_cleaned_episodes", "manual_20260805_episodes",
            "base_episodes", "manual_20260813_episodes", "episodes", "samples", "forward",
            "turn_left", "turn_right", "stop", "subset_episode_counts",
        ],
    )

    subset_summary = {
        subset: {
            "episodes": len({str(item["video_id"]) for item in records}),
            "samples": len(records),
            "unique_images": len({frame for item in records for frame in item["frames"]}),
            "actions": dict(Counter(action_kind(item) for item in records)),
        }
        for subset, records in sorted(subset_annotations.items())
    }
    summary = {
        "builder": Path(__file__).name,
        "source_root": str(source_root),
        "output_root": str(output_root),
        "image_mode": args.image_mode,
        "source_data_modified": False,
        "layout": "train/<subset>/<episode>/images + per-episode annotations/manifest",
        "num_samples": len(annotations),
        "num_episodes": len(grouped),
        "num_tasks": len(task_rows),
        "subsets": subset_summary,
    }
    summary["integrity"] = verify(build_root, annotations, args.image_mode)
    (build_root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Episode-structured NaVILA RealNav Dog dataset", "",
        f"- Source: `{source_root}`",
        f"- Image mode: `{args.image_mode}`",
        f"- Episodes: {len(grouped)}",
        f"- Samples: {len(annotations)}",
        f"- Integrity passed: {summary['integrity']['passed']}", "",
        "## Subsets", "",
        "| Subset | Episodes | Samples | Unique images |",
        "|---|---:|---:|---:|",
    ]
    for subset, item in subset_summary.items():
        lines.append(f"| {subset} | {item['episodes']} | {item['samples']} | {item['unique_images']} |")
    lines.extend(
        [
            "", "## Directed tasks", "",
            "`Total eps` counts episodes from all three subsets. `Samples` and the four action columns count supervised training examples, not raw 10 Hz frames.", "",
            "| Start | End | Total eps | Samples | Forward | Left | Right | Stop |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in task_rows:
        lines.append(
            f"| {row['start_label']} | {row['end_label']} | {row['episodes']} | {row['samples']} | "
            f"{row['forward']} | {row['turn_left']} | {row['turn_right']} | {row['stop']} |"
        )
    lines.extend(
        [
            "", "## Training contract", "",
            "Use this directory as `REALNAV_DATA_ROOT`. The model reads the global `annotations.json` and `train/`.",
            "Each `train/<subset>/<episode>/` is self-contained and contains its own annotations and manifest.",
            "The `subsets/<name>/` entries can also be used as `REALNAV_DATA_ROOT` for subset-only training.", "",
        ]
    )
    (build_root / "DATASET_OVERVIEW.md").write_text("\n".join(lines), encoding="utf-8")

    build_root.rename(output_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
