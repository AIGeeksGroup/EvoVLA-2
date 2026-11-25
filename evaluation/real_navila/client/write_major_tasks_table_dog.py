#!/usr/bin/env python3
"""Write a booktabs table for a trajectory-gated NaVILA replay run."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DISPLAY = {
    "wall-side starting point": "Wall-side start",
    "curtain": "curtain",
    "wall-end area": "wall-end area",
    "open door": "open door",
    "pillar area": "pillar area",
    "cabinet": "cabinet",
    "inside the room": "inside the room",
    "glass door": "glass door",
    "closed door": "closed door",
    "table area": "table area",
    "window-side starting point": "Window-side start",
}


def pct(numerator: int, denominator: int) -> str:
    value = 100.0 * numerator / max(denominator, 1)
    return f"${numerator}/{denominator}$ ({value:.1f}\\%)"


def latex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    trajectories = json.loads((run_dir / "trajectory_summary.json").read_text(encoding="utf-8"))["trajectories"]
    annotations = json.loads(Path(config["annotations"]).read_text(encoding="utf-8"))
    selected_indices = config["indices"]

    labels_by_video: dict[str, tuple[str, str]] = {}
    for index in selected_indices:
        record = annotations[index]
        meta = record.get("meta") or {}
        labels_by_video.setdefault(
            str(record.get("video_id", "")),
            (
                str(meta.get("segment_start_label") or record.get("q", "unknown")),
                str(meta.get("segment_end_label") or ""),
            ),
        )

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for trajectory in trajectories:
        key = labels_by_video[str(trajectory["video_id"])]
        groups[key].append(trajectory)

    rows = []
    for (start, end), items in groups.items():
        num_trajectories = len(items)
        samples = sum(int(item["num_samples"]) for item in items)
        requests = sum(int(item["num_attempted"]) for item in items)
        matched_requests = sum(int(item["matched_prefix_requests"]) for item in items)
        matched_gt = sum(int(item["matched_prefix_gt_samples"]) for item in items)
        successes = sum(bool(item["full_success"]) for item in items)
        rows.append(
            {
                "start": start,
                "end": end,
                "trajectories": num_trajectories,
                "samples": samples,
                "requests": requests,
                "matched_requests": matched_requests,
                "avg_gt_prefix": matched_gt / max(num_trajectories, 1),
                "successes": successes,
            }
        )
    rows.sort(key=lambda row: (-row["samples"], row["start"], row["end"]))

    total_trajectories = sum(row["trajectories"] for row in rows)
    total_samples = sum(row["samples"] for row in rows)
    total_requests = sum(row["requests"] for row in rows)
    total_matched = sum(row["matched_requests"] for row in rows)
    total_successes = sum(row["successes"] for row in rows)
    total_matched_gt = sum(row["avg_gt_prefix"] * row["trajectories"] for row in rows)

    checkpoint = args.checkpoint.resolve()
    checkpoint_name = checkpoint.name
    label_suffix = "".join(char for char in checkpoint_name if char.isdigit()) or "intermediate"
    lines = [
        "% Requires \\usepackage{booktabs}.",
        f"% Checkpoint: {latex_escape(str(checkpoint))}.",
        "% Dataset split: training trajectories (diagnostic replay, not held-out generalization).",
        "% Protocol: stop each trajectory after its first non-equivalent prediction.",
        "% A predicted macro action may consume consecutive same-direction GT actions.",
        "% Requests: model queries made before trajectory gating stops evaluation.",
        "% Matched req.: action-equivalent model requests, including macro equivalence.",
        "% Avg. GT prefix: mean GT actions consumed before the first mismatch.",
        "\\begin{table}[t]",
        "  \\centering",
        f"  \\caption{{Intermediate offline trajectory-prefix evaluation of the four largest real-robot navigation tasks using {latex_escape(checkpoint_name)}.}}",
        f"  \\label{{tab:navila_dog_top4_combined0813_{label_suffix}}}",
        "  \\begin{tabular}{lrrrrrr}",
        "    \\toprule",
        "    Task & Traj. & Samples & Requests & Matched req. & Avg. GT prefix & Full success \\\\",
        "    \\midrule",
    ]
    for row in rows:
        start = DISPLAY.get(row["start"], row["start"])
        end = DISPLAY.get(row["end"], row["end"])
        lines.extend(
            [
                f"    {latex_escape(start)} $\\rightarrow$ {latex_escape(end)}",
                f"      & {row['trajectories']} & {row['samples']} & {row['requests']} & "
                f"{pct(row['matched_requests'], row['requests'])} & {row['avg_gt_prefix']:.2f} & "
                f"{pct(row['successes'], row['trajectories'])} \\\\",
            ]
        )
    lines.extend(
        [
            "    \\midrule",
            "    Total",
            f"      & {total_trajectories} & {total_samples} & {total_requests} & "
            f"{pct(total_matched, total_requests)} & {total_matched_gt / max(total_trajectories, 1):.2f} & "
            f"{pct(total_successes, total_trajectories)} \\\\",
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    output = args.output or (run_dir / "major_tasks_table.tex")
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
