#!/usr/bin/env python3
"""Materialize the user's 2026-08-06 label decisions as a non-mutating review plan.

The source annotations/CSVs are never edited. Outputs go under dataset/sum.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from audit_manual_navila_capture import SheetItem, make_contact_sheet, old_endpoint_labels, write_csv


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def old_decision(index: int, original: str) -> tuple[str, str]:
    if 1 <= index <= 25:
        return original, "user confirmed"
    if index == 30:
        return "closed door", "user corrected this segment endpoint to the closed door"
    if 26 <= index <= 34 or index == 38:
        return "pillar area", "pillar-side location, facing the closed door"
    if index in {35, 36, *range(40, 48)}:
        return "pillar area", "pillar-side location, facing the cabinet"
    if index in {37, 39, 48, 49, 51, 52}:
        return "table area", "user corrected to table-side location"
    if index in {50, 63}:
        return "window-side starting point", "user corrected/confirmed as window-side start"
    if 53 <= index <= 62:
        return "wall-side starting point", "user confirmed wall-side start"
    if 64 <= index <= 75:
        return "closed door", "user corrected wooden-cabinet label to closed door"
    raise ValueError(f"No old decision for review index {index}")


NEW_CORRECTIONS = {
    15: 2,
    18: 2,
    79: 3,
    100: 2,
    107: 2,
}

EXPECTED_NEW_KEYS = {
    15: ("20260805_111839", 9, 1),
    18: ("20260805_111839", 13, 1),
    79: ("20260805_115222", 30, 2),
    100: ("20260805_115222", 27, 3),
    107: ("20260805_120919", 1, 3),
}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sum_root = repo_root / "dataset/sum"
    plan_root = sum_root / "relabel_plan_20260806"
    anomaly_root = sum_root / "remaining_anomalies"
    plan_root.mkdir(parents=True, exist_ok=True)
    anomaly_root.mkdir(parents=True, exist_ok=True)

    old_rows = [row for row in read_csv(sum_root / "old_waypoint_occurrences.csv") if row["image_exists"] == "True"]
    old_lookup: dict[tuple[str, str], str] = {}
    old_plan: list[dict] = []
    for index, row in enumerate(old_rows, 1):
        corrected, note = old_decision(index, row["label"])
        output = {
            "review_index": index,
            **row,
            "original_label": row["label"],
            "corrected_label": corrected,
            "changed": corrected != row["label"],
            "user_note": note,
        }
        old_plan.append(output)
        old_lookup[(row["source"], row["endpoint_key"])] = corrected
    write_csv(
        plan_root / "old_endpoint_relabel_plan.csv",
        old_plan,
        [
            "review_index", "source", "session", "endpoint_key", "original_label", "corrected_label", "changed",
            "role", "image_path", "user_note",
        ],
    )

    annotations_path = repo_root / "dataset/data_dog/NaVILA-RealNav-Dog-Marked-Plus0629/annotations.json"
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    old_task_counts: Counter[tuple[str, str]] = Counter()
    old_segment_rows: dict[str, dict] = {}
    for entry in annotations:
        meta = entry.get("meta", {})
        segment_id = str(meta.get("segment_id") or entry.get("video_id"))
        source = str(meta.get("merged_source_prefix") or meta.get("source") or "unknown")
        inferred_start, inferred_end = old_endpoint_labels(entry)
        start_key = str(meta.get("segment_start_key") or f"{segment_id}:start")
        end_key = str(meta.get("segment_end_key") or f"{segment_id}:end")
        start_label = old_lookup.get((source, start_key), inferred_start)
        end_label = old_lookup.get((source, end_key), inferred_end)
        old_task_counts[(start_label, end_label)] += 1
        segment = old_segment_rows.setdefault(
            segment_id,
            {
                "segment_id": segment_id,
                "source": source,
                "start_label": start_label,
                "end_label": end_label,
                "num_examples": 0,
                "start_image": str((annotations_path.parent / "train" / entry["frames"][-1]).resolve(strict=False)),
                "end_image": str((annotations_path.parent / "train" / entry["frames"][-1]).resolve(strict=False)),
            },
        )
        segment["num_examples"] += 1
        segment["end_image"] = str((annotations_path.parent / "train" / entry["frames"][-1]).resolve(strict=False))
    write_csv(
        plan_root / "old_task_summary_after_user_labels.csv",
        [
            {"start_label": start, "end_label": end, "num_examples": count, "same_label": start == end}
            for (start, end), count in sorted(old_task_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
        ["start_label", "end_label", "num_examples", "same_label"],
    )

    new_rows = read_csv(sum_root / "new_marker_occurrences.csv")
    sessions = sorted({row["session"] for row in new_rows})
    session_order = {session: index for index, session in enumerate(sessions)}
    indexed_new_rows = sorted(new_rows, key=lambda row: (int(row["point_id"]), session_order[row["session"]], int(row["marker_id"])))
    new_plan: list[dict] = []
    new_lookup: dict[tuple[str, int], int] = {}
    for index, row in enumerate(indexed_new_rows, 1):
        original = int(row["point_id"])
        corrected = NEW_CORRECTIONS.get(index, original)
        if row["session"] == "20260805_121146":
            corrected = 1
        if index in EXPECTED_NEW_KEYS:
            actual = (row["session"], int(row["marker_id"]), original)
            if actual != EXPECTED_NEW_KEYS[index]:
                raise RuntimeError(f"New review index {index} drifted: expected {EXPECTED_NEW_KEYS[index]}, got {actual}")
        output = {
            "review_index": index,
            **row,
            "original_point_id": original,
            "corrected_point_id": corrected,
            "changed": corrected != original,
            "user_note": "user visual correction" if corrected != original else "user confirmed",
        }
        new_plan.append(output)
        new_lookup[(row["session"], int(row["marker_id"]))] = corrected
    write_csv(
        plan_root / "new_marker_relabel_plan.csv",
        new_plan,
        [
            "review_index", "session", "marker_id", "original_point_id", "corrected_point_id", "changed", "sample_id",
            "x_m", "y_m", "yaw_deg", "image_path", "departure_sample_id", "departure_yaw_deg", "departure_image_path", "user_note",
        ],
    )

    segment_rows = read_csv(sum_root / "new_segment_audit.csv")
    corrected_segments: list[dict] = []
    new_pair_episode_counts: Counter[tuple[int, int]] = Counter()
    for row in segment_rows:
        start = new_lookup[(row["session"], int(row["start_marker_id"]))]
        end = new_lookup[(row["session"], int(row["end_marker_id"]))]
        pure_rotation = row["pure_rotation_candidate"] == "True"
        output = {
            **row,
            "corrected_start_point_id": start,
            "corrected_end_point_id": end,
            "same_point_after_correction": start == end,
            "rotation_point_conflict_after_correction": pure_rotation and start != end,
        }
        corrected_segments.append(output)
        new_pair_episode_counts[(start, end)] += 1
    write_csv(
        plan_root / "new_segment_audit_after_user_labels.csv",
        corrected_segments,
        list(corrected_segments[0].keys()),
    )
    write_csv(
        plan_root / "new_raw_episode_pair_summary_after_user_labels.csv",
        [
            {"start_point_id": start, "end_point_id": end, "raw_marker_to_marker_episodes": count, "same_point": start == end}
            for (start, end), count in sorted(new_pair_episode_counts.items())
        ],
        ["start_point_id", "end_point_id", "raw_marker_to_marker_episodes", "same_point"],
    )

    merged_old_segment = "20260703_153451_S19_M19_to_M20"
    old_same_before_merge = [row for row in old_segment_rows.values() if row["start_label"] == row["end_label"]]
    old_same = [row for row in old_same_before_merge if row["segment_id"] != merged_old_segment]
    old_same_items: list[SheetItem] = []
    for row in old_same:
        old_same_items.extend(
            [
                SheetItem(Path(row["start_image"]), f"{row['segment_id']} START | {row['start_label']}"),
                SheetItem(Path(row["end_image"]), f"{row['segment_id']} END | {row['end_label']}", flagged=True),
            ]
        )
    make_contact_sheet(
        old_same_items,
        "REMAINING OLD anomaly after user relabels: same physical waypoint task",
        anomaly_root / "old_same_point_segments_after_relabel.jpg",
        cols=2,
    )

    unresolved_rotation_segments = [row for row in corrected_segments if row["rotation_point_conflict_after_correction"]]
    unresolved_keys = {
        (row["session"], marker_id)
        for row in unresolved_rotation_segments
        for marker_id in (int(row["start_marker_id"]), int(row["end_marker_id"]))
    }
    rotation_items: list[SheetItem] = []
    for row in new_plan:
        key = (row["session"], int(row["marker_id"]))
        if key not in unresolved_keys:
            continue
        rotation_items.extend(
            [
                SheetItem(Path(row["image_path"]), f"{row['session']} M{row['marker_id']} arrival | P{row['corrected_point_id']}", flagged=True),
                SheetItem(Path(row["departure_image_path"]), f"{row['session']} M{row['marker_id']} departure | P{row['corrected_point_id']}", flagged=True),
            ]
        )
    make_contact_sheet(
        rotation_items,
        "REMAINING NEW anomaly: pure rotation but physical point IDs differ",
        anomaly_root / "new_rotation_point_conflict_after_relabel.jpg",
        cols=3,
    )

    corrected_old_by_label: dict[str, list[dict]] = {}
    for row in old_plan:
        corrected_old_by_label.setdefault(row["corrected_label"], []).append(row)
    corrected_new_by_point: dict[int, list[dict]] = {}
    for row in new_plan:
        corrected_new_by_point.setdefault(int(row["corrected_point_id"]), []).append(row)

    def comparison(old_labels: list[str], new_points: list[int], title: str, filename: str) -> None:
        items: list[SheetItem] = []
        for label in old_labels:
            items.extend(SheetItem(Path(row["image_path"]), f"OLD {label} | index {row['review_index']}") for row in corrected_old_by_label.get(label, []))
        for point in new_points:
            items.extend(SheetItem(Path(row["image_path"]), f"NEW P{point} | {row['session']} M{row['marker_id']}") for row in corrected_new_by_point.get(point, []))
        make_contact_sheet(items, title, anomaly_root / filename, cols=4)

    comparison(["closed door"], [4], "CONFIRMED DISTINCT: OLD closed-door front vs NEW P4 open-door front", "old_closed_door_vs_new_p4.jpg")
    comparison(["table area"], [3], "CONFIRMED DISTINCT: OLD table-side vs NEW P3 wall-end", "old_table_area_vs_new_p3.jpg")
    comparison(["window-side starting point"], [1, 2], "CONFIRMED DISTINCT: OLD window start vs NEW P1 wall start / P2 curtain", "old_window_start_vs_new_p1_p2.jpg")

    readme = [
        "# Remaining anomalies after applying the user's index decisions (review only)",
        "",
        "No source annotation, marker CSV, image, training path, or merged dataset was modified.",
        "",
        "## Confirmed relabel plan",
        "",
        "- Old endpoint plan: `../relabel_plan_20260806/old_endpoint_relabel_plan.csv`",
        "- New marker plan: `../relabel_plan_20260806/new_marker_relabel_plan.csv`",
        "",
        "## Final decisions",
        "",
        f"1. Remaining old same-point navigation segments after the final merge rule: {len(old_same)}. The adjacent M18→M19 and M19→M20 segments are merged into one pillar-area→closed-door episode and the premature M19 stop is removed.",
        f"2. New pure-rotation segments with conflicting point IDs: {len(unresolved_rotation_segments)}. Session `20260805_121146` is confirmed as P1 rotation.",
        "3. OLD `closed door` and NEW P4 `open door` are distinct waypoints.",
        "4. OLD `table area` and NEW P3 `wall-end area` are distinct waypoints.",
        "5. OLD `window-side starting point`, NEW P1 `wall-side starting point`, and NEW P2 `curtain` are distinct waypoints.",
        "6. Same-point full-rotation episodes have no grounded visual target and are excluded from point-to-point navigation SFT, while retained in the audit manifest.",
        "",
        "## Images",
        "",
        "- `old_same_point_segments_after_relabel.jpg`",
        "- `new_rotation_point_conflict_after_relabel.jpg`",
        "- `old_closed_door_vs_new_p4.jpg`",
        "- `old_table_area_vs_new_p3.jpg`",
        "- `old_window_start_vs_new_p1_p2.jpg`",
        "",
    ]
    (anomaly_root / "README.md").write_text("\n".join(readme), encoding="utf-8")

    summary = {
        "source_modified": False,
        "old_endpoint_changes": sum(bool(row["changed"]) for row in old_plan),
        "new_marker_changes": sum(bool(row["changed"]) for row in new_plan),
        "remaining_old_same_point_segments": old_same,
        "merged_old_intermediate_segment": merged_old_segment,
        "remaining_new_rotation_point_conflicts": unresolved_rotation_segments,
    }
    (plan_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"plan_root": str(plan_root), "anomaly_root": str(anomaly_root), "old_changes": summary["old_endpoint_changes"], "new_changes": summary["new_marker_changes"], "remaining_old_same": len(old_same), "remaining_rotation_conflicts": len(unresolved_rotation_segments)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
