#!/usr/bin/env python3
"""Plot top-down trajectories and Enter markers for marked Go2 captures."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from textwrap import shorten

import matplotlib.pyplot as plt


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def f(row: dict, key: str) -> float:
    return float(row[key])


def label_for(label_map: dict[str, str], session: str, source: str) -> str:
    return label_map.get(f"{session}:{source}", "")


def load_label_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def session_dirs(input_root: Path) -> list[Path]:
    return sorted(path for path in input_root.iterdir() if (path / "samples.csv").is_file())


def add_marker_annotations(ax, session: str, markers: list[dict], label_map: dict[str, str], fontsize: int = 7):
    for marker in markers:
        marker_id = marker["marker_id"]
        label = label_for(label_map, session, f"M{marker_id}")
        x, y = f(marker, "x_m"), f(marker, "y_m")
        ax.scatter([x], [y], s=34, c="tab:red", edgecolors="black", zorder=5)
        text = f"M{marker_id}"
        if label:
            text += f" {shorten(label, width=18, placeholder='…')}"
        ax.annotate(text, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=fontsize)


def plot_one_session(session_dir: Path, output_path: Path, label_map: dict[str, str]) -> None:
    session = session_dir.name
    samples = read_csv(session_dir / "samples.csv")
    markers = read_csv(session_dir / "markers.csv")
    xs = [f(row, "x_m") for row in samples]
    ys = [f(row, "y_m") for row in samples]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
    ax.plot(xs, ys, "-", color="0.35", linewidth=1.2, alpha=0.85)
    ax.scatter([xs[0]], [ys[0]], s=42, c="tab:green", edgecolors="black", label="sample0", zorder=6)
    sample0_label = label_for(label_map, session, "sample0")
    ax.annotate(
        "sample0" + (f" {shorten(sample0_label, width=22, placeholder='…')}" if sample0_label else ""),
        (xs[0], ys[0]),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=7,
    )
    add_marker_annotations(ax, session, markers, label_map, fontsize=7)
    ax.set_title(session)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_all_sessions(input_root: Path, output_path: Path, label_map: dict[str, str]) -> None:
    dirs = session_dirs(input_root)
    fig, ax = plt.subplots(figsize=(10, 7), dpi=180)
    for session_dir in dirs:
        samples = read_csv(session_dir / "samples.csv")
        xs = [f(row, "x_m") for row in samples]
        ys = [f(row, "y_m") for row in samples]
        ax.plot(xs, ys, "-", linewidth=0.8, alpha=0.45)

    for session_dir in dirs:
        session = session_dir.name
        markers = read_csv(session_dir / "markers.csv")
        for marker in markers:
            marker_id = marker["marker_id"]
            x, y = f(marker, "x_m"), f(marker, "y_m")
            ax.scatter([x], [y], s=16, c="tab:red", edgecolors="black", linewidths=0.3, zorder=5)
            if session in {"20260703_151952", "20260703_152459", "20260703_152606"}:
                ax.annotate(f"{session[-4:]} M{marker_id}", (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6)

    ax.set_title("All marked captures: top-down trajectories")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_grid(input_root: Path, output_path: Path, label_map: dict[str, str]) -> None:
    dirs = session_dirs(input_root)
    cols = 3
    rows = math.ceil(len(dirs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.0, rows * 4.2), dpi=160)
    axes_flat = axes.flatten()
    for ax in axes_flat:
        ax.axis("off")
    for ax, session_dir in zip(axes_flat, dirs):
        ax.axis("on")
        session = session_dir.name
        samples = read_csv(session_dir / "samples.csv")
        markers = read_csv(session_dir / "markers.csv")
        xs = [f(row, "x_m") for row in samples]
        ys = [f(row, "y_m") for row in samples]
        ax.plot(xs, ys, "-", color="0.35", linewidth=0.9)
        ax.scatter([xs[0]], [ys[0]], s=20, c="tab:green", edgecolors="black", zorder=6)
        add_marker_annotations(ax, session, markers, label_map, fontsize=5)
        ax.set_title(session, fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linewidth=0.25, alpha=0.5)
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_root", type=Path, default=repo_root / "data_dog" / "marked_capture")
    parser.add_argument(
        "--label_map",
        type=Path,
        default=repo_root / "data_dog" / "marked_capture_review" / "label_map_0703_auto.json",
    )
    parser.add_argument("--output_dir", type=Path, default=repo_root / "data_dog" / "marked_capture_review")
    parser.add_argument(
        "--focus",
        nargs="*",
        default=["20260703_151952", "20260703_152459", "20260703_152606", "20260703_153451"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    label_map = load_label_map(args.label_map)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_all_sessions(args.input_root, args.output_dir / "trajectory_all_sessions.png", label_map)
    plot_grid(args.input_root, args.output_dir / "trajectory_session_grid.png", label_map)
    for session in args.focus:
        session_dir = args.input_root / session
        if session_dir.is_dir():
            plot_one_session(session_dir, args.output_dir / f"trajectory_{session}.png", label_map)
    print(args.output_dir)


if __name__ == "__main__":
    main()
