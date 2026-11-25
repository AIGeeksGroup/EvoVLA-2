#!/usr/bin/env python3
"""Audit old/new Go2 RealNav data and build waypoint review artifacts.

This script is intentionally read-only with respect to the source datasets. It
only writes reports and contact sheets under ``dataset/sum``. It does not clean,
convert, merge, relabel, or change the training data root.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont, ImageOps


EXPECTED_NEW_POINTS = {
    1: "wall-side starting point",
    2: "curtain area",
    3: "wall-corner area",
    4: "open doorway",
    5: "inside room",
    6: "pillar area",
    7: "in front of cabinet",
    8: "in front of glass door",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_int(row: dict[str, str], key: str) -> int:
    return int(float(row[key]))


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def median_xy(rows: Sequence[dict[str, str]]) -> tuple[float, float]:
    return (
        statistics.median(as_float(row, "x_m") for row in rows),
        statistics.median(as_float(row, "y_m") for row in rows),
    )


def distance_xy(row: dict[str, str], center: tuple[float, float]) -> float:
    return math.hypot(as_float(row, "x_m") - center[0], as_float(row, "y_m") - center[1])


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "unnamed"


def load_font(size: int) -> ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if path.is_file():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def verify_image_paths(paths: Iterable[Path]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for path in paths:
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            errors.append({"path": str(path.resolve(strict=False)), "error": f"{type(exc).__name__}: {exc}"})
    return errors


@dataclass(frozen=True)
class SheetItem:
    image_path: Path
    caption: str
    flagged: bool = False


def make_contact_sheet(
    items: Sequence[SheetItem],
    title: str,
    output_path: Path,
    cols: int = 4,
    thumb_size: tuple[int, int] = (320, 220),
) -> None:
    if not items:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title_h = 54
    caption_h = 58
    gap = 8
    cell_w = thumb_size[0] + gap * 2
    cell_h = thumb_size[1] + caption_h + gap * 2
    rows = math.ceil(len(items) / cols)
    sheet = Image.new("RGB", (cols * cell_w, title_h + rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    title_font = load_font(24)
    caption_font = load_font(15)
    draw.text((12, 12), title, fill="black", font=title_font)

    for index, item in enumerate(items):
        row, col = divmod(index, cols)
        x = col * cell_w + gap
        y = title_h + row * cell_h + gap
        try:
            image = ImageOps.fit(open_rgb(item.image_path), thumb_size, method=Image.Resampling.LANCZOS)
            sheet.paste(image, (x, y))
        except Exception as exc:  # retain a visible audit failure instead of aborting all output
            image = Image.new("RGB", thumb_size, "#dddddd")
            ImageDraw.Draw(image).text((8, 8), f"IMAGE ERROR\n{type(exc).__name__}", fill="red", font=caption_font)
            sheet.paste(image, (x, y))
        border = "#d00000" if item.flagged else "#505050"
        draw.rectangle((x, y, x + thumb_size[0] - 1, y + thumb_size[1] - 1), outline=border, width=4 if item.flagged else 1)
        caption = item.caption
        if len(caption) > 92:
            caption = caption[:89] + "..."
        words = caption.split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if draw.textlength(candidate, font=caption_font) <= thumb_size[0]:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        draw.multiline_text((x, y + thumb_size[1] + 4), "\n".join(lines[:3]), fill=border, font=caption_font, spacing=2)

    sheet.save(output_path, quality=92, subsampling=0)


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_old_frame(old_root: Path, entry: dict) -> Path:
    frames = entry.get("frames") or []
    if not frames:
        return Path("/nonexistent/no_frame")
    return old_root / "train" / frames[-1]


def old_endpoint_labels(entry: dict) -> tuple[str, str]:
    meta = entry.get("meta", {})
    start = str(meta.get("segment_start_label") or "").strip()
    end = str(meta.get("segment_end_label") or "").strip()
    if start and end:
        return start, end
    match = re.match(r"^Navigate from the (.+?) to the (.+?) and stop(?: in front of it)?\.$", str(entry.get("q", "")))
    if match:
        return start or match.group(1), end or match.group(2)
    return start or "unknown", end or "unknown"


def audit_old_dataset(old_root: Path, output_root: Path) -> dict:
    annotations_path = old_root / "annotations.json"
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    segments: dict[str, list[dict]] = defaultdict(list)
    for entry in annotations:
        segments[str(entry.get("meta", {}).get("segment_id", entry.get("video_id", "unknown")))].append(entry)

    occurrences: dict[tuple[str, str], dict] = {}
    same_label_segments: list[dict] = []
    same_label_items: list[SheetItem] = []
    for segment_id, entries in segments.items():
        first, last = entries[0], entries[-1]
        first_meta, last_meta = first.get("meta", {}), last.get("meta", {})
        start_label, _ = old_endpoint_labels(first)
        _, end_label = old_endpoint_labels(last)
        source = str(first_meta.get("merged_source_prefix") or first_meta.get("source") or "unknown")
        session = str(first_meta.get("session") or "unknown")
        if start_label == end_label:
            start_image = resolve_old_frame(old_root, first)
            end_image = resolve_old_frame(old_root, last)
            same_label_segments.append(
                {
                    "segment_id": segment_id,
                    "source": source,
                    "session": session,
                    "start_label": start_label,
                    "end_label": end_label,
                    "num_examples": len(entries),
                    "start_image_path": str(start_image.resolve(strict=False)),
                    "end_image_path": str(end_image.resolve(strict=False)),
                }
            )
            same_label_items.extend(
                [
                    SheetItem(start_image, f"{segment_id} START | {start_label}"),
                    SheetItem(end_image, f"{segment_id} END | {end_label}", flagged=True),
                ]
            )
        candidates = [
            (
                str(first_meta.get("segment_start_key") or f"{segment_id}:start"),
                start_label,
                resolve_old_frame(old_root, first),
                "segment_start",
            ),
            (
                str(last_meta.get("segment_end_key") or f"{segment_id}:end"),
                end_label,
                resolve_old_frame(old_root, last),
                "segment_end",
            ),
        ]
        for endpoint_key, label, image_path, role in candidates:
            key = (source, endpoint_key)
            existing = occurrences.get(key)
            row = {
                "source": source,
                "session": session,
                "endpoint_key": endpoint_key,
                "label": label,
                "role": role,
                "image_path": str(image_path.resolve(strict=False)),
                "image_exists": image_path.is_file(),
            }
            if existing is None or (role == "segment_end" and existing["role"] != "segment_end"):
                occurrences[key] = row

    occurrence_rows = sorted(occurrences.values(), key=lambda row: (row["label"], row["source"], row["endpoint_key"]))
    label_examples = Counter()
    question_counts = Counter()
    action_counts = Counter()
    source_counts = Counter()
    task_counts = Counter()
    for entry in annotations:
        meta = entry.get("meta", {})
        start_label, end_label = old_endpoint_labels(entry)
        label_examples[start_label] += 1
        label_examples[end_label] += 1
        question_counts[str(entry.get("q", ""))] += 1
        action_counts[str(meta.get("action_kind") or entry.get("a", "unknown"))] += 1
        source_counts[str(meta.get("merged_source_prefix") or meta.get("source") or "unknown")] += 1
        task_counts[(start_label, end_label, str(entry.get("q", "")))] += 1

    by_label: dict[str, list[SheetItem]] = defaultdict(list)
    for row in occurrence_rows:
        if row["image_exists"]:
            by_label[row["label"]].append(
                SheetItem(Path(row["image_path"]), f'{row["label"]} | {row["source"]} | {row["endpoint_key"]}')
            )

    old_dir = output_root / "old_waypoints_by_name"
    all_items: list[SheetItem] = []
    for label in sorted(by_label):
        items = by_label[label]
        all_items.extend(items)
        make_contact_sheet(items, f"OLD waypoint: {label} ({len(items)} endpoint occurrences)", old_dir / f"{safe_slug(label)}.jpg")
    make_contact_sheet(all_items, f"OLD training dataset: all waypoint endpoint images ({len(all_items)})", output_root / "old_waypoints_all.jpg", cols=5)
    make_contact_sheet(
        same_label_items,
        "OLD semantically ambiguous segments: start label equals end label",
        output_root / "old_same_label_segments.jpg",
        cols=2,
    )

    comparisons = [
        ("cabinet", "wooden cabinet", "compare_cabinet_vs_wooden_cabinet.jpg"),
        ("doorway", "closed door", "compare_doorway_vs_closed_door.jpg"),
    ]
    for left, right, filename in comparisons:
        items = by_label.get(left, []) + by_label.get(right, [])
        make_contact_sheet(items, f"OLD label comparison: {left} VS {right}", output_root / filename, cols=4)

    write_csv(
        output_root / "old_waypoint_occurrences.csv",
        occurrence_rows,
        ["source", "session", "endpoint_key", "label", "role", "image_path", "image_exists"],
    )
    label_rows = [
        {
            "label": label,
            "endpoint_occurrences": len(by_label[label]),
            "annotation_endpoint_mentions": label_examples[label],
        }
        for label in sorted(by_label)
    ]
    write_csv(
        output_root / "old_waypoint_name_summary.csv",
        label_rows,
        ["label", "endpoint_occurrences", "annotation_endpoint_mentions"],
    )
    write_csv(
        output_root / "old_task_summary.csv",
        [
            {"start_label": start, "end_label": end, "num_examples": count, "instruction": question}
            for (start, end, question), count in sorted(task_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
        ["start_label", "end_label", "num_examples", "instruction"],
    )
    referenced_images = sorted({old_root / "train" / frame for entry in annotations for frame in entry.get("frames", [])})
    missing_referenced_images = [str(path.resolve(strict=False)) for path in referenced_images if not path.is_file()]
    decode_errors = verify_image_paths(referenced_images)
    return {
        "num_examples": len(annotations),
        "num_segments": len(segments),
        "num_endpoint_occurrences": len(occurrence_rows),
        "labels": label_rows,
        "source_example_counts": dict(source_counts),
        "action_counts": dict(action_counts),
        "question_counts": dict(question_counts),
        "missing_endpoint_images": [row for row in occurrence_rows if not row["image_exists"]],
        "same_label_segments": same_label_segments,
        "image_integrity": {
            "unique_referenced_images": len(referenced_images),
            "missing": len(missing_referenced_images),
            "decode_errors": len(decode_errors),
            "missing_paths": missing_referenced_images,
            "decode_error_details": decode_errors,
        },
    }


def marker_cluster_candidates(markers: Sequence[dict[str, str]]) -> list[dict]:
    by_point: dict[int, list[dict[str, str]]] = defaultdict(list)
    for marker in markers:
        by_point[as_int(marker, "point_id")].append(marker)
    centers = {point_id: median_xy(rows) for point_id, rows in by_point.items()}
    candidates: list[dict] = []
    for marker in markers:
        point_id = as_int(marker, "point_id")
        peers = [row for row in by_point[point_id] if row is not marker]
        own_center = median_xy(peers) if peers else centers[point_id]
        own_distance = distance_xy(marker, own_center)
        other_distances = sorted(
            (distance_xy(marker, center), other_id) for other_id, center in centers.items() if other_id != point_id
        )
        nearest_other_distance, nearest_other_id = other_distances[0] if other_distances else (float("inf"), -1)
        # Coordinate checks are session-local only. The margin avoids flagging normal
        # waypoint radius/heading variation as a typo.
        coordinate_flag = bool(
            len(peers) >= 1
            and own_distance > 0.50
            and nearest_other_distance + 0.35 < own_distance
        )
        candidates.append(
            {
                "marker_id": as_int(marker, "marker_id"),
                "point_id": point_id,
                "x_m": as_float(marker, "x_m"),
                "y_m": as_float(marker, "y_m"),
                "own_center_distance_m": own_distance,
                "nearest_other_point_id": nearest_other_id,
                "nearest_other_center_distance_m": nearest_other_distance,
                "coordinate_flag": coordinate_flag,
            }
        )
    return candidates


def first_resumed_sample_id(samples: Sequence[dict[str, str]], marker: dict[str, str]) -> int:
    resume_time = as_int(marker, "capture_resume_time_ns")
    marker_sample_id = as_int(marker, "latest_sample_id")
    for row in samples[marker_sample_id + 1 :]:
        if as_int(row, "image_receive_time_ns") >= resume_time:
            return as_int(row, "sample_id")
    return marker_sample_id


def segment_metrics(
    samples: Sequence[dict[str, str]],
    start: dict[str, str],
    end: dict[str, str],
) -> dict:
    # Capture is paused after a marker. The operator may rotate the robot before
    # resuming, so a trainable segment starts at the first post-resume sample,
    # not at the pre-pause marker image.
    start_id = first_resumed_sample_id(samples, start)
    end_id = as_int(end, "latest_sample_id")
    rows = samples[start_id : end_id + 1]
    if len(rows) < 2:
        return {
            "num_samples": len(rows),
            "start_sample_id": start_id,
            "end_sample_id": end_id,
            "duration_s": 0.0,
            "net_xy_m": 0.0,
            "path_xy_m": 0.0,
            "net_yaw_deg": 0.0,
            "total_abs_yaw_deg": 0.0,
            "motion_counts": {},
            "pure_rotation_candidate": False,
        }
    path_xy = 0.0
    total_abs_yaw = 0.0
    for left, right in zip(rows, rows[1:]):
        path_xy += math.hypot(as_float(right, "x_m") - as_float(left, "x_m"), as_float(right, "y_m") - as_float(left, "y_m"))
        total_abs_yaw += abs(wrap_to_pi(as_float(right, "yaw_rad") - as_float(left, "yaw_rad")))
    net_xy = math.hypot(as_float(rows[-1], "x_m") - as_float(rows[0], "x_m"), as_float(rows[-1], "y_m") - as_float(rows[0], "y_m"))
    net_yaw = wrap_to_pi(as_float(rows[-1], "yaw_rad") - as_float(rows[0], "yaw_rad"))
    motion_counts = Counter(row.get("motion_class", "unknown") for row in rows)
    duration_s = (as_int(rows[-1], "image_receive_time_ns") - as_int(rows[0], "image_receive_time_ns")) / 1e9
    rotating = motion_counts.get("turn_only", 0) + motion_counts.get("mixed", 0)
    translation_fraction = motion_counts.get("translation_only", 0) / len(rows)
    pure_rotation = bool(
        net_xy < 0.25
        and total_abs_yaw > math.radians(90)
        and rotating / len(rows) > 0.15
        and translation_fraction < 0.15
    )
    return {
        "num_samples": len(rows),
        "start_sample_id": start_id,
        "end_sample_id": end_id,
        "duration_s": duration_s,
        "net_xy_m": net_xy,
        "path_xy_m": path_xy,
        "net_yaw_deg": math.degrees(net_yaw),
        "total_abs_yaw_deg": math.degrees(total_abs_yaw),
        "motion_counts": dict(motion_counts),
        "pure_rotation_candidate": pure_rotation,
    }


def plot_session_trajectory(session: str, samples: Sequence[dict[str, str]], markers: Sequence[dict[str, str]], output_path: Path) -> None:
    xs = [as_float(row, "x_m") for row in samples]
    ys = [as_float(row, "y_m") for row in samples]
    fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
    ax.plot(xs, ys, color="0.35", linewidth=0.9)
    ax.scatter([xs[0]], [ys[0]], c="green", s=35, edgecolors="black", zorder=4)
    for marker in markers:
        x, y = as_float(marker, "x_m"), as_float(marker, "y_m")
        marker_id, point_id = as_int(marker, "marker_id"), as_int(marker, "point_id")
        ax.scatter([x], [y], c="red", s=30, edgecolors="black", zorder=5)
        ax.annotate(f"M{marker_id}/P{point_id}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_title(f"New manual capture {session}")
    ax.set_xlabel("session-local x / m")
    ax.set_ylabel("session-local y / m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def audit_new_dataset(new_root: Path, output_root: Path) -> dict:
    session_dirs = sorted(path for path in new_root.iterdir() if path.is_dir() and (path / "samples.csv").is_file())
    session_summaries: list[dict] = []
    all_markers: list[dict] = []
    all_segments: list[dict] = []
    all_candidates: list[dict] = []
    marker_items_by_point: dict[int, list[SheetItem]] = defaultdict(list)
    departure_items_by_point: dict[int, list[SheetItem]] = defaultdict(list)

    for session_dir in session_dirs:
        session = session_dir.name
        samples = read_csv(session_dir / "samples.csv")
        markers = read_csv(session_dir / "markers.csv")
        meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
        sample_ids = [as_int(row, "sample_id") for row in samples]
        contiguous = sample_ids == list(range(len(samples)))
        monotonic_time = all(
            as_int(left, "image_receive_time_ns") < as_int(right, "image_receive_time_ns")
            for left, right in zip(samples, samples[1:])
        )
        image_paths = [session_dir / row["image_file"] for row in samples]
        missing_images = [str(path) for path in image_paths if not path.is_file()]
        zero_size_images = [str(path) for path in image_paths if path.is_file() and path.stat().st_size == 0]
        decode_errors = verify_image_paths(image_paths)
        motion_counts = Counter(row.get("motion_class", "unknown") for row in samples)
        marker_candidates = marker_cluster_candidates(markers)
        candidate_by_marker = {row["marker_id"]: row for row in marker_candidates}

        for marker in markers:
            marker_id, point_id = as_int(marker, "marker_id"), as_int(marker, "point_id")
            candidate = candidate_by_marker[marker_id]
            image_path = session_dir / marker["latest_image_file"]
            departure_sample_id = first_resumed_sample_id(samples, marker)
            departure_sample = samples[departure_sample_id]
            departure_image_path = session_dir / departure_sample["image_file"]
            row = {
                "session": session,
                "marker_id": marker_id,
                "point_id": point_id,
                "expected_name": EXPECTED_NEW_POINTS.get(point_id, "UNKNOWN"),
                "sample_id": as_int(marker, "latest_sample_id"),
                "x_m": as_float(marker, "x_m"),
                "y_m": as_float(marker, "y_m"),
                "yaw_deg": math.degrees(as_float(marker, "yaw_rad")),
                "image_path": str(image_path.resolve(strict=False)),
                "departure_sample_id": departure_sample_id,
                "departure_yaw_deg": math.degrees(as_float(departure_sample, "yaw_rad")),
                "departure_image_path": str(departure_image_path.resolve(strict=False)),
                **{key: value for key, value in candidate.items() if key not in {"marker_id", "point_id", "x_m", "y_m"}},
            }
            all_markers.append(row)
            marker_items_by_point[point_id].append(
                SheetItem(
                    image_path,
                    f"P{point_id} {EXPECTED_NEW_POINTS.get(point_id, 'UNKNOWN')} | {session} M{marker_id} | yaw={row['yaw_deg']:.0f}deg",
                    flagged=bool(candidate["coordinate_flag"]),
                )
            )
            departure_items_by_point[point_id].append(
                SheetItem(
                    departure_image_path,
                    f"P{point_id} departure | {session} after M{marker_id} | yaw={row['departure_yaw_deg']:.0f}deg",
                    flagged=bool(candidate["coordinate_flag"]),
                )
            )
            if candidate["coordinate_flag"]:
                all_candidates.append(row)

        for start, end in zip(markers, markers[1:]):
            metrics = segment_metrics(samples, start, end)
            motion_counts_segment = metrics.pop("motion_counts")
            start_point, end_point = as_int(start, "point_id"), as_int(end, "point_id")
            same_point_rotation = bool(start_point == end_point and metrics["pure_rotation_candidate"])
            conflicting_rotation_labels = bool(start_point != end_point and metrics["pure_rotation_candidate"])
            all_segments.append(
                {
                    "session": session,
                    "start_marker_id": as_int(start, "marker_id"),
                    "end_marker_id": as_int(end, "marker_id"),
                    "start_point_id": start_point,
                    "end_point_id": end_point,
                    **metrics,
                    "stationary_samples": motion_counts_segment.get("stationary", 0),
                    "translation_only_samples": motion_counts_segment.get("translation_only", 0),
                    "turn_only_samples": motion_counts_segment.get("turn_only", 0),
                    "mixed_samples": motion_counts_segment.get("mixed", 0),
                    "same_point_rotation": same_point_rotation,
                    "conflicting_rotation_labels": conflicting_rotation_labels,
                }
            )

        jumps = []
        pause_pose_changes = []
        for left, right in zip(samples, samples[1:]):
            step_xy = math.hypot(as_float(right, "x_m") - as_float(left, "x_m"), as_float(right, "y_m") - as_float(left, "y_m"))
            step_yaw = abs(wrap_to_pi(as_float(right, "yaw_rad") - as_float(left, "yaw_rad")))
            dt_s = (as_int(right, "image_receive_time_ns") - as_int(left, "image_receive_time_ns")) / 1e9
            if step_xy > 0.25 or step_yaw > math.radians(45):
                jump = {"left_sample_id": as_int(left, "sample_id"), "right_sample_id": as_int(right, "sample_id"), "gap_s": dt_s, "step_xy_m": step_xy, "step_yaw_deg": math.degrees(step_yaw)}
                if dt_s > 0.5:
                    pause_pose_changes.append(jump)
                else:
                    jumps.append(jump)

        session_summaries.append(
            {
                "session": session,
                "num_samples": len(samples),
                "num_markers": len(markers),
                "point_sequence": [as_int(row, "point_id") for row in markers],
                "target_hz": meta.get("target_hz"),
                "actual_hz": meta.get("actual_hz"),
                "contiguous_sample_ids": contiguous,
                "monotonic_image_times": monotonic_time,
                "missing_images": len(missing_images),
                "zero_size_images": len(zero_size_images),
                "decode_errors": len(decode_errors),
                "decode_error_details": decode_errors,
                "motion_counts": dict(motion_counts),
                "large_pose_jumps": jumps,
                "pause_boundary_pose_changes": pause_pose_changes,
            }
        )
        plot_session_trajectory(session, samples, markers, output_root / "new_session_trajectories" / f"{session}.png")

    new_dir = output_root / "new_waypoints_by_id"
    all_items: list[SheetItem] = []
    for point_id in sorted(marker_items_by_point):
        items = marker_items_by_point[point_id]
        all_items.extend(items)
        make_contact_sheet(
            items,
            f"NEW P{point_id}: {EXPECTED_NEW_POINTS.get(point_id, 'UNKNOWN')} ({len(items)} markers; red=coordinate candidate)",
            new_dir / f"point_{point_id}_{safe_slug(EXPECTED_NEW_POINTS.get(point_id, 'unknown'))}.jpg",
            cols=4,
        )
        make_contact_sheet(
            departure_items_by_point[point_id],
            f"NEW P{point_id}: first images after marker pause/resume ({len(items)}; red=coordinate candidate)",
            new_dir / f"point_{point_id}_{safe_slug(EXPECTED_NEW_POINTS.get(point_id, 'unknown'))}_departure.jpg",
            cols=4,
        )
    make_contact_sheet(all_items, f"NEW capture: all marker images ({len(all_items)}; red=coordinate candidate)", output_root / "new_waypoints_all.jpg", cols=5)

    candidate_items = [
        SheetItem(
            Path(row["image_path"]),
            f"{row['session']} M{row['marker_id']} | current=P{row['point_id']} | coordinate suggestion=P{row['nearest_other_point_id']}",
            flagged=True,
        )
        for row in all_candidates
    ]
    make_contact_sheet(
        candidate_items,
        "NEW marker-ID candidates (red; confirm before relabeling)",
        output_root / "new_mislabel_candidates.jpg",
        cols=4,
    )

    rotation_conflicts = [row for row in all_segments if row["conflicting_rotation_labels"]]
    rotation_marker_keys = {
        (row["session"], marker_id)
        for row in rotation_conflicts
        for marker_id in (row["start_marker_id"], row["end_marker_id"])
    }
    rotation_items = [
        SheetItem(
            Path(row["image_path"]),
            f"{row['session']} M{row['marker_id']} | entered P{row['point_id']} | arrival yaw={row['yaw_deg']:.0f}deg",
            flagged=True,
        )
        for row in all_markers
        if (row["session"], row["marker_id"]) in rotation_marker_keys
    ]
    make_contact_sheet(
        rotation_items,
        "NEW pure-rotation markers with conflicting point IDs (confirm physical point)",
        output_root / "new_rotation_label_conflicts.jpg",
        cols=4,
    )

    marker_fields = [
        "session", "marker_id", "point_id", "expected_name", "sample_id", "x_m", "y_m", "yaw_deg", "image_path",
        "departure_sample_id", "departure_yaw_deg", "departure_image_path",
        "own_center_distance_m", "nearest_other_point_id", "nearest_other_center_distance_m", "coordinate_flag",
    ]
    write_csv(output_root / "new_marker_occurrences.csv", all_markers, marker_fields)
    write_csv(output_root / "new_mislabel_candidates.csv", all_candidates, marker_fields)
    segment_fields = [
        "session", "start_marker_id", "end_marker_id", "start_point_id", "end_point_id", "start_sample_id", "end_sample_id", "num_samples", "duration_s",
        "net_xy_m", "path_xy_m", "net_yaw_deg", "total_abs_yaw_deg", "stationary_samples", "translation_only_samples",
        "turn_only_samples", "mixed_samples", "pure_rotation_candidate", "same_point_rotation", "conflicting_rotation_labels",
    ]
    write_csv(output_root / "new_segment_audit.csv", all_segments, segment_fields)

    return {
        "num_sessions": len(session_dirs),
        "num_samples": sum(row["num_samples"] for row in session_summaries),
        "num_markers": len(all_markers),
        "image_integrity": {
            "checked_images": sum(row["num_samples"] for row in session_summaries),
            "missing": sum(row["missing_images"] for row in session_summaries),
            "zero_size": sum(row["zero_size_images"] for row in session_summaries),
            "decode_errors": sum(row["decode_errors"] for row in session_summaries),
        },
        "sessions": session_summaries,
        "coordinate_mislabel_candidates": all_candidates,
        "pure_rotation_segments": [row for row in all_segments if row["pure_rotation_candidate"]],
        "conflicting_rotation_label_segments": rotation_conflicts,
    }


def write_review_markdown(output_root: Path, old: dict, new: dict) -> None:
    lines = [
        "# NaVILA real-data review (no merge/relabel applied)",
        "",
        "This directory contains review artifacts only. Source annotations, marker CSVs, images, and the training data root were not modified.",
        "",
        "## Old training dataset",
        "",
        f"- Examples: {old['num_examples']}",
        f"- Segments: {old['num_segments']}",
        f"- Endpoint occurrences: {old['num_endpoint_occurrences']}",
        f"- Sources: `{json.dumps(old['source_example_counts'], ensure_ascii=False)}`",
        f"- Image integrity: {old['image_integrity']['unique_referenced_images']} unique referenced images, "
        f"missing={old['image_integrity']['missing']}, decode_errors={old['image_integrity']['decode_errors']}",
        "",
        "Waypoint names:",
        "",
    ]
    for row in old["labels"]:
        lines.append(f"- `{row['label']}`: {row['endpoint_occurrences']} endpoint images")
    lines += [
        "",
        "Manual comparisons:",
        "",
        "- `compare_cabinet_vs_wooden_cabinet.jpg`",
        "- `compare_doorway_vs_closed_door.jpg`",
        "- `old_same_label_segments.jpg`",
        "",
        "## New manual capture",
        "",
        f"- Sessions: {new['num_sessions']}",
        f"- Samples/images: {new['num_samples']}",
        f"- Marker events: {new['num_markers']}",
        f"- Image integrity: checked={new['image_integrity']['checked_images']}, missing={new['image_integrity']['missing']}, "
        f"zero_size={new['image_integrity']['zero_size']}, decode_errors={new['image_integrity']['decode_errors']}",
        "",
        "Session marker sequences:",
        "",
    ]
    for session in new["sessions"]:
        lines.append(
            f"- `{session['session']}`: {' -> '.join('P'+str(point) for point in session['point_sequence'])}; "
            f"samples={session['num_samples']}, actual_hz={session['actual_hz']}"
        )
    lines += [
        "",
        "## Items requiring human confirmation",
        "",
        "Coordinate candidates are based only on coordinates within the same session. Coordinates are never compared across power cycles/sessions.",
        "",
    ]
    if new["coordinate_mislabel_candidates"]:
        for row in new["coordinate_mislabel_candidates"]:
            lines.append(
                f"- `{row['session']} M{row['marker_id']}` is P{row['point_id']} but is closer to the session-local P{row['nearest_other_point_id']} center "
                f"({row['nearest_other_center_distance_m']:.2f} m vs own {row['own_center_distance_m']:.2f} m)."
            )
    else:
        lines.append("- No coordinate-cluster candidate passed the conservative threshold.")
    if old["same_label_segments"]:
        lines += ["", "Old segments whose start/end semantic names are identical (exclude or relabel before retraining):", ""]
        for row in old["same_label_segments"]:
            lines.append(
                f"- `{row['segment_id']}`: `{row['start_label']}` -> `{row['end_label']}`, {row['num_examples']} examples."
            )
    if new["conflicting_rotation_label_segments"]:
        lines += ["", "Pure-rotation segments whose start/end point IDs differ (do not train as navigation segments before confirmation):", ""]
        for row in new["conflicting_rotation_label_segments"]:
            lines.append(
                f"- `{row['session']} M{row['start_marker_id']} P{row['start_point_id']} -> M{row['end_marker_id']} P{row['end_point_id']}`: "
                f"net_xy={row['net_xy_m']:.2f} m, accumulated_yaw={row['total_abs_yaw_deg']:.1f} deg."
            )
    lines += [
        "",
        "## Current hold",
        "",
        "No cleaning, relabeling, conversion, merge, training-script edit, or training launch has been performed. Confirm the visual labels and suspected marker IDs first.",
        "",
    ]
    (output_root / "REVIEW_REQUIRED.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--old-root",
        type=Path,
        default=repo_root / "dataset/data_dog/NaVILA-RealNav-Dog-Marked-Plus0629",
    )
    parser.add_argument("--new-root", type=Path, default=repo_root / "dataset/manual_navila_capture")
    parser.add_argument("--output-root", type=Path, default=repo_root / "dataset/sum")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    old = audit_old_dataset(args.old_root.resolve(), args.output_root.resolve())
    new = audit_new_dataset(args.new_root.resolve(), args.output_root.resolve())
    summary = {"old_training_dataset": old, "new_manual_capture": new, "merge_performed": False, "source_modified": False}
    (args.output_root / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_review_markdown(args.output_root, old, new)
    print(json.dumps({"output_root": str(args.output_root.resolve()), "old_examples": old["num_examples"], "new_samples": new["num_samples"], "new_markers": new["num_markers"], "coordinate_candidates": len(new["coordinate_mislabel_candidates"]), "rotation_label_conflicts": len(new["conflicting_rotation_label_segments"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
