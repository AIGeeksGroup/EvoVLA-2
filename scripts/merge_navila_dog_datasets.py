#!/usr/bin/env python3
"""Merge multiple NaVILA dog dataset roots into one training root."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_or_link(source: Path, destination: Path, mode: str) -> None:
    if destination.exists() or destination.is_symlink():
        return
    ensure_dir(destination.parent)
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        destination.symlink_to(source.resolve())


def parse_source(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        path = Path(spec)
        return path.name, path
    prefix, path = spec.split("=", 1)
    prefix = prefix.strip()
    if not prefix:
        raise ValueError(f"empty prefix in source spec: {spec}")
    return prefix, Path(path)


def action_kind(example: dict) -> str:
    meta = example.get("meta", {})
    if "action_kind" in meta:
        return str(meta["action_kind"])
    text = str(example.get("a", ""))
    if "stop" in text:
        return "stop"
    if "move forward" in text:
        return "forward"
    if "turn left" in text:
        return "turn_left"
    if "turn right" in text:
        return "turn_right"
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--image_mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Dataset root or prefix=/path/to/root. Can be provided multiple times.",
    )
    args = parser.parse_args()

    output_train = args.output_root / "train"
    ensure_dir(output_train)
    merged = []
    source_summaries = []
    action_stats: Counter = Counter()

    for spec in args.source:
        prefix, root = parse_source(spec)
        root = root.resolve()
        annotations_path = root / "annotations.json"
        train_root = root / "train"
        if not annotations_path.is_file():
            raise FileNotFoundError(f"missing annotations: {annotations_path}")
        if not train_root.is_dir():
            raise FileNotFoundError(f"missing train dir: {train_root}")
        data = json.loads(annotations_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{annotations_path} must contain a JSON list")

        before = len(merged)
        local_stats: Counter = Counter()
        for index, example in enumerate(data):
            new_example = dict(example)
            new_frames = []
            for frame in example["frames"]:
                source_image = train_root / frame
                if not source_image.exists():
                    raise FileNotFoundError(f"missing frame: {source_image}")
                destination_relative = f"{prefix}/{frame}"
                copy_or_link(source_image, output_train / destination_relative, args.image_mode)
                new_frames.append(destination_relative)
            new_example["frames"] = new_frames
            new_example["video_id"] = f"{prefix}/{example.get('video_id', index)}"
            meta = dict(example.get("meta", {}))
            meta["merged_source_prefix"] = prefix
            meta["merged_source_root"] = str(root)
            new_example["meta"] = meta
            merged.append(new_example)
            kind = action_kind(new_example)
            local_stats[kind] += 1
            action_stats[kind] += 1

        source_summaries.append(
            {
                "prefix": prefix,
                "root": str(root),
                "num_examples": len(merged) - before,
                "action_stats": dict(local_stats),
            }
        )
        print(f"[Source] {prefix}: {len(merged) - before} examples, stats={dict(local_stats)}")

    ensure_dir(args.output_root)
    (args.output_root / "annotations.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "num_examples": len(merged),
        "action_stats": dict(action_stats),
        "image_mode": args.image_mode,
        "sources": source_summaries,
    }
    (args.output_root / "merge_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done: {args.output_root / 'annotations.json'}")
    print(f"Done: {args.output_root / 'merge_summary.json'}")


if __name__ == "__main__":
    main()
