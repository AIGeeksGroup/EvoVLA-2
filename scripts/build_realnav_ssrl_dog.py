"""Build offline real-robot SSRL data for NaVILA Go2 navigation logs.

This script is intentionally conservative: it does not update a policy online
on the robot.  It turns real demonstrations plus optional stage labels/Ground
Plan memory into:

1. transitions.jsonl: reward-scored navigation transitions.
2. preference_pairs.jsonl: synthetic chosen/rejected pairs for later DPO-style work.
3. sft_high_reward/: a NaVILA-compatible SFT dataset filtered by SSRL reward.

Stage labels are optional but recommended.  Without them the reward falls back
to action execution quality and safety signals available in commands.csv.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


STOP_TEXT = "I think I should stop because I have finished the instruction."

LABEL_TEMPLATE_FIELDS = {
    "subgoal_id": None,
    "subgoal_progress_delta": None,
    "expected_observation_match": None,
    "visual_anchor_consistency": None,
    "anchor_visible": None,
    "subgoal_done": None,
    "target_visible": None,
    "target_reachable": None,
    "observation_stable": None,
    "handoff_ready": None,
    "handoff_success": None,
    "collision": None,
    "fall": None,
    "unsafe": None,
    "human_intervention": None,
    "failure_reason": "",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    ensure_dir(path.parent)
    count = 0
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def as_float(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_bool(value: Any, default: Optional[bool] = False) -> Optional[bool]:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


def discover_raw_sessions(raw_root: Path) -> Dict[str, Path]:
    sessions: Dict[str, Path] = {}
    if raw_root.is_dir():
        for csv_path in raw_root.rglob("commands.csv"):
            sessions[csv_path.parent.name] = csv_path.parent
    return sessions


def load_path_map(path: Optional[Path], key_names: Sequence[str]) -> Dict[str, Path]:
    if path is None:
        return {}
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a JSON object mapping session name to path")
    result: Dict[str, Path] = {}
    for session, value in data.items():
        candidate: Optional[str] = None
        if isinstance(value, str):
            candidate = value
        elif isinstance(value, dict):
            for key in key_names:
                if value.get(key):
                    candidate = str(value[key])
                    break
        if candidate:
            result[str(session)] = Path(candidate).expanduser()
    return result


def load_ground_plan(
    lookup_keys: Sequence[str],
    raw_sessions: Mapping[str, Path],
    plan_map: Mapping[str, Path],
    default_plan: Optional[Path],
) -> Optional[Dict[str, Any]]:
    candidates: List[Path] = []
    for key in lookup_keys:
        if key in plan_map:
            candidates.append(plan_map[key])
    for key in lookup_keys:
        if key in raw_sessions:
            candidates.append(raw_sessions[key] / "ground_plan.json")
    if default_plan is not None:
        candidates.append(default_plan)

    for path in candidates:
        if path.is_file():
            plan = read_json(path)
            if isinstance(plan, dict):
                return plan
            raise ValueError(f"Ground Plan must be a JSON object: {path}")
    return None


def normalize_stage_labels(data: Any) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    if data is None:
        return {}, {}

    if isinstance(data, list):
        episode = {}
        steps = data
    elif isinstance(data, dict):
        steps_obj = data.get("steps", data.get("labels", None))
        if steps_obj is None:
            numeric_items = []
            for key, value in data.items():
                if str(key).isdigit() and isinstance(value, dict):
                    item = dict(value)
                    item.setdefault("command_id", int(key))
                    numeric_items.append(item)
            steps = numeric_items
        else:
            steps = steps_obj
        episode = {
            key: value
            for key, value in data.items()
            if key not in {"steps", "labels"} and not str(key).isdigit()
        }
    else:
        raise ValueError("Stage label JSON must be an object or a list")

    labels: Dict[int, Dict[str, Any]] = {}
    if not isinstance(steps, list):
        raise ValueError("Stage label steps must be a list")
    for item in steps:
        if not isinstance(item, dict):
            continue
        command_id = item.get("command_id", item.get("source_command_id"))
        if command_id is None or command_id == "":
            continue
        labels[int(command_id)] = dict(item)

    return episode, labels


def load_stage_labels(
    lookup_keys: Sequence[str],
    raw_sessions: Mapping[str, Path],
    label_map: Mapping[str, Path],
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]], Optional[Path]]:
    candidates: List[Path] = []
    for key in lookup_keys:
        if key in label_map:
            candidates.append(label_map[key])
    for key in lookup_keys:
        if key in raw_sessions:
            candidates.append(raw_sessions[key] / "ssrl_labels.json")

    for path in candidates:
        if path.is_file():
            episode, labels = normalize_stage_labels(read_json(path))
            return episode, labels, path
    return {}, {}, None


def action_kind(sample: Mapping[str, Any]) -> str:
    meta = sample.get("meta", {})
    command = str(meta.get("source_command", "")).strip()
    if command in {"forward", "turn_left", "turn_right", "stop"}:
        return command
    kind = str(meta.get("action_kind", "")).strip()
    if kind in {"forward", "turn_left", "turn_right", "stop"}:
        return kind

    text = str(sample.get("a", "")).lower()
    if "stop" in text:
        return "stop"
    if "turn left" in text:
        return "turn_left"
    if "turn right" in text:
        return "turn_right"
    if "move forward" in text:
        return "forward"
    return "unknown"


def command_id(sample: Mapping[str, Any]) -> int:
    meta = sample.get("meta", {})
    for key in ("source_command_id", "current_sample_id", "sample_id", "step_id"):
        value = meta.get(key)
        if value is not None and value != "":
            return int(value)
    return -1


def dataset_key(sample: Mapping[str, Any]) -> str:
    meta = sample.get("meta", {})
    return str(sample.get("video_id") or meta.get("segment_id") or meta.get("session") or "unknown")


def lookup_keys_for_sample(sample: Mapping[str, Any]) -> List[str]:
    meta = sample.get("meta", {})
    raw_keys = [sample.get("video_id"), meta.get("segment_id"), meta.get("session")]
    result: List[str] = []
    seen = set()
    for value in raw_keys:
        if value is None:
            continue
        key = str(value).strip()
        if key and key not in seen:
            result.append(key)
            seen.add(key)
    return result or ["unknown"]


def first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key not in mapping:
            continue
        value = mapping[key]
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def scalar_label(label: Mapping[str, Any], keys: Sequence[str], default: float = 0.0) -> float:
    value = first_present(label, keys)
    if value is None:
        return default
    return float(clamp(as_float(value, default) or default, -1.0, 1.0))


def bool_label(label: Mapping[str, Any], keys: Sequence[str], default: bool = False) -> bool:
    value = first_present(label, keys)
    if value is None:
        return default
    return bool(as_bool(value, default))


def is_stop_sample(sample: Mapping[str, Any]) -> bool:
    return action_kind(sample) == "stop"


def execution_score(sample: Mapping[str, Any], args: argparse.Namespace) -> float:
    meta = sample.get("meta", {})
    kind = action_kind(sample)
    target = abs(as_float(meta.get("target_value"), 0.0) or 0.0)
    forward = as_float(meta.get("delta_forward_m"), 0.0) or 0.0
    lateral = abs(as_float(meta.get("delta_lateral_m"), 0.0) or 0.0)
    yaw_deg = as_float(meta.get("delta_yaw_deg"), 0.0) or 0.0

    if kind == "stop":
        drift = abs(forward) + lateral + abs(yaw_deg) / 90.0
        return clamp(1.0 - drift / args.stop_drift_scale, 0.0, 1.0)

    if kind == "forward":
        dist_score = 1.0 - abs(forward - target) / args.forward_error_scale_m
        yaw_score = 1.0 - abs(yaw_deg) / args.forward_yaw_error_scale_deg
        lat_score = 1.0 - lateral / args.lateral_error_scale_m
        return clamp(0.7 * dist_score + 0.2 * yaw_score + 0.1 * lat_score, 0.0, 1.0)

    if kind in {"turn_left", "turn_right"}:
        angle_score = 1.0 - abs(abs(yaw_deg) - target) / args.turn_error_scale_deg
        translation_score = 1.0 - (abs(forward) + lateral) / args.turn_translation_scale_m
        direction_ok = (kind == "turn_left" and yaw_deg > -1.0) or (kind == "turn_right" and yaw_deg < 1.0)
        direction_score = 1.0 if direction_ok else 0.0
        return clamp(0.75 * angle_score + 0.15 * translation_score + 0.10 * direction_score, 0.0, 1.0)

    return 0.0


def compute_reward(
    sample: Mapping[str, Any],
    label: Mapping[str, Any],
    episode_label: Mapping[str, Any],
    final_command_id: int,
    args: argparse.Namespace,
) -> Tuple[float, Dict[str, float], List[str]]:
    meta = sample.get("meta", {})
    kind = action_kind(sample)
    notes: List[str] = []

    timed_out = bool(as_bool(meta.get("timed_out"), False))
    unsafe = timed_out or bool_label(label, ["collision", "fall", "unsafe", "human_intervention"], False)
    if unsafe:
        notes.append("unsafe_or_timeout")

    r_execution = execution_score(sample, args)
    r_safety = -1.0 if unsafe else 1.0

    r_subgoal = scalar_label(label, ["subgoal_progress_delta", "progress_delta"], 0.0)
    if bool_label(label, ["subgoal_done"], False):
        r_subgoal += args.subgoal_done_bonus
    if label.get("failure_reason"):
        r_subgoal -= args.failure_penalty
        notes.append("failure_reason")
    r_subgoal = clamp(r_subgoal, -1.0, 1.0)

    r_match = scalar_label(label, ["expected_observation_match", "observation_match"], 0.0)
    r_anchor = scalar_label(label, ["visual_anchor_consistency", "anchor_consistency"], 0.0)
    if bool_label(label, ["anchor_visible"], False):
        r_anchor = max(r_anchor, args.anchor_visible_bonus)
    r_match = clamp(r_match, 0.0, 1.0)
    r_anchor = clamp(r_anchor, 0.0, 1.0)

    handoff_ready = bool_label(label, ["handoff_ready"], False)
    handoff_success = bool_label(label, ["handoff_success"], False)
    episode_success = bool(as_bool(episode_label.get("episode_success"), False))
    terminal_stop_success = (
        args.assume_terminal_stop_success
        and kind == "stop"
        and command_id(sample) == final_command_id
        and not unsafe
    )

    r_handoff = 0.0
    if kind == "stop":
        if handoff_success or episode_success or terminal_stop_success:
            r_handoff = 1.0
        elif handoff_ready:
            r_handoff = 0.5
            notes.append("stop_when_handoff_ready_unverified")
        else:
            r_handoff = -1.0
            notes.append("possible_false_stop")
    elif handoff_ready:
        r_handoff = -0.25
        notes.append("missed_handoff_opportunity")

    atomic_steps = max(1, int(meta.get("atomic_steps", 1)))
    r_step = -args.step_cost * atomic_steps

    components = {
        "execution": r_execution,
        "safety": r_safety,
        "subgoal": r_subgoal,
        "expected_observation_match": r_match,
        "visual_anchor": r_anchor,
        "handoff": r_handoff,
        "step_cost": r_step,
    }
    total = (
        args.w_execution * r_execution
        + args.w_safety * r_safety
        + args.w_subgoal * r_subgoal
        + args.w_match * r_match
        + args.w_anchor * r_anchor
        + args.w_handoff * r_handoff
        + r_step
    )
    return round(total, 6), {key: round(value, 6) for key, value in components.items()}, notes


def plan_subgoal(plan: Mapping[str, Any], subgoal_id: Optional[int]) -> Optional[Mapping[str, Any]]:
    subgoals = plan.get("ground_plan", [])
    if not isinstance(subgoals, list) or not subgoals:
        return None
    if subgoal_id is None:
        return subgoals[0] if isinstance(subgoals[0], dict) else None
    for subgoal in subgoals:
        if isinstance(subgoal, dict) and subgoal.get("subgoal_id") == subgoal_id:
            return subgoal
    return None


def compact_plan_instruction(
    base_instruction: str,
    plan: Optional[Mapping[str, Any]],
    label: Mapping[str, Any],
    args: argparse.Namespace,
) -> str:
    if not args.plan_conditioned_prompt or not plan:
        return base_instruction

    subgoal_value = first_present(label, ["subgoal_id", "active_subgoal_id"])
    subgoal_id = int(subgoal_value) if subgoal_value is not None else args.default_subgoal_id
    subgoal = plan_subgoal(plan, subgoal_id)
    if not subgoal:
        summary = str(plan.get("plan_summary", "")).strip()
        return f"{base_instruction} Ground Plan memory: {summary}".strip()

    anchor = subgoal.get("visual_anchor", {})
    anchor_desc = ""
    if isinstance(anchor, dict):
        anchor_desc = str(anchor.get("description", "")).strip()
    parts = [
        base_instruction.strip(),
        f"Ground Plan active subgoal {subgoal.get('subgoal_id')} ({subgoal.get('navigation_mode')}): "
        f"{subgoal.get('instruction')}",
        f"Expected observation: {subgoal.get('expected_observation')}",
        f"Visual anchor: {anchor_desc}",
        f"Success condition: {subgoal.get('success_condition')}",
        "Do not stop or hand off unless the active subgoal and handoff conditions are verified from the ground view.",
    ]
    return " ".join(part for part in parts if part and part != "None")


def build_transition(
    sample: Mapping[str, Any],
    reward: float,
    components: Mapping[str, float],
    label: Mapping[str, Any],
    episode_label: Mapping[str, Any],
    plan: Optional[Mapping[str, Any]],
    notes: Sequence[str],
) -> Dict[str, Any]:
    return {
        "schema_version": "realnav_ssrl_v1",
        "video_id": sample.get("video_id"),
        "frames": sample.get("frames", []),
        "instruction": sample.get("q", ""),
        "action_text": sample.get("a", ""),
        "reward": reward,
        "reward_components": dict(components),
        "stage_label": dict(label),
        "episode_label": dict(episode_label),
        "ground_plan_summary": (plan or {}).get("plan_summary"),
        "meta": {
            **dict(sample.get("meta", {})),
            "action_kind": action_kind(sample),
            "ssrl_notes": list(notes),
        },
    }


def action_target_value(sample: Mapping[str, Any], default: float) -> float:
    value = as_float(sample.get("meta", {}).get("target_value"), default)
    if value is None:
        return default
    return abs(value)


def rejected_action_text(sample: Mapping[str, Any], label: Mapping[str, Any]) -> str:
    kind = action_kind(sample)
    handoff_ready = bool_label(label, ["handoff_ready"], False)
    if kind == "stop":
        return "The next action is move forward 25 cm."
    if not handoff_ready:
        return STOP_TEXT
    if kind == "turn_left":
        deg = int(round(clamp(action_target_value(sample, 15.0), 15.0, 90.0)))
        return f"The next action is turn right {deg} degree."
    if kind == "turn_right":
        deg = int(round(clamp(action_target_value(sample, 15.0), 15.0, 90.0)))
        return f"The next action is turn left {deg} degree."
    if kind == "forward":
        return "The next action is turn left 30 degree."
    return STOP_TEXT


def build_preference_pair(
    sample: Mapping[str, Any],
    prompt: str,
    reward: float,
    components: Mapping[str, float],
    label: Mapping[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rejected = rejected_action_text(sample, label)
    return {
        "schema_version": "realnav_ssrl_preference_v1",
        "video_id": sample.get("video_id"),
        "frames": sample.get("frames", []),
        "q": prompt,
        "chosen": sample.get("a", ""),
        "rejected": rejected,
        "meta": {
            **dict(sample.get("meta", {})),
            "chosen_reward": reward,
            "rejected_reward": round(reward - args.preference_margin, 6),
            "reward_components": dict(components),
            "pair_source": "synthetic_negative_from_stage_reward",
        },
    }


def copy_or_link_frame(source_train: Path, output_train: Path, relative_path: str, image_mode: str) -> bool:
    source = source_train / relative_path
    if not source.is_file():
        return False
    dest = output_train / relative_path
    if dest.exists() or dest.is_symlink():
        return True
    ensure_dir(dest.parent)
    if image_mode == "copy":
        shutil.copy2(source, dest)
    elif image_mode == "symlink":
        dest.symlink_to(source.resolve())
    else:
        raise ValueError(f"Unsupported image_mode: {image_mode}")
    return True


def materialize_sft_dataset(
    selected_samples: Sequence[Mapping[str, Any]],
    source_train: Path,
    output_root: Path,
    image_mode: str,
) -> Counter:
    output_train = output_root / "train"
    ensure_dir(output_train)
    stats: Counter = Counter()
    for sample in selected_samples:
        for frame in sample.get("frames", []):
            if copy_or_link_frame(source_train, output_train, str(frame), image_mode):
                stats["frames_ok"] += 1
            else:
                stats["missing_frame"] += 1
    return stats


def select_high_reward(
    scored: Sequence[Mapping[str, Any]],
    min_reward: float,
    top_fraction: float,
    keep_terminal_stop: bool,
) -> List[Mapping[str, Any]]:
    candidates = [item for item in scored if float(item["reward"]) >= min_reward]
    if 0.0 < top_fraction < 1.0 and candidates:
        ranked = sorted(candidates, key=lambda item: float(item["reward"]), reverse=True)
        keep_n = max(1, int(math.ceil(len(ranked) * top_fraction)))
        keep_ids = {id(item) for item in ranked[:keep_n]}
        candidates = [item for item in candidates if id(item) in keep_ids]

    if keep_terminal_stop:
        existing = {id(item) for item in candidates}
        for item in scored:
            sample = item["sample"]
            notes = item.get("notes", [])
            if id(item) not in existing and is_stop_sample(sample) and "possible_false_stop" not in notes:
                candidates.append(item)
                existing.add(id(item))

    order = {id(item): index for index, item in enumerate(scored)}
    return sorted(candidates, key=lambda item: order[id(item)])


def reward_summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0}
    sorted_values = sorted(values)
    return {
        "count": len(values),
        "mean": round(mean(values), 6),
        "std": round(pstdev(values), 6) if len(values) > 1 else 0.0,
        "min": round(sorted_values[0], 6),
        "p25": round(sorted_values[int((len(sorted_values) - 1) * 0.25)], 6),
        "median": round(sorted_values[int((len(sorted_values) - 1) * 0.50)], 6),
        "p75": round(sorted_values[int((len(sorted_values) - 1) * 0.75)], 6),
        "max": round(sorted_values[-1], 6),
    }


def write_label_templates(samples: Sequence[Mapping[str, Any]], output_dir: Path) -> Dict[str, str]:
    ensure_dir(output_dir)
    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[dataset_key(sample)].append(sample)

    label_map: Dict[str, str] = {}
    for session, items in grouped.items():
        steps = []
        for sample in sorted(items, key=command_id):
            meta = sample.get("meta", {})
            step = {
                "command_id": command_id(sample),
                "action_text": sample.get("a", ""),
                "current_image_file": meta.get("current_image_file"),
                "future_image_file": meta.get("future_image_file"),
                **LABEL_TEMPLATE_FIELDS,
            }
            steps.append(step)
        template = {
            "schema_version": "realnav_ssrl_labels_v1",
            "session": session,
            "episode_success": None,
            "notes": "Fill these labels after inspecting the episode and Ground Plan.",
            "steps": steps,
        }
        path = output_dir / f"{session}.json"
        write_json(path, template)
        label_map[session] = str(path)
    return label_map


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build offline SSRL artifacts from NaVILA Go2 real-robot data")
    parser.add_argument(
        "--source_data_root",
        type=Path,
        default=repo_root / "data_dog" / "NaVILA-RealNav-Dog-Marked-Plus0629",
        help="Converted NaVILA realnav dataset containing annotations.json and train/.",
    )
    parser.add_argument(
        "--raw_sessions_root",
        type=Path,
        default=repo_root / "data_dog",
        help="Root containing raw Go2 sessions with commands.csv and optional ground_plan.json/ssrl_labels.json.",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=repo_root / "data_dog" / "NaVILA-RealNav-Dog-Marked-Plus0629-SSRL",
    )
    parser.add_argument("--session_plan_map", type=Path, default=None)
    parser.add_argument("--stage_label_map", type=Path, default=None)
    parser.add_argument("--default_ground_plan", type=Path, default=None)
    parser.add_argument("--image_mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--plan_conditioned_prompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--default_subgoal_id", type=int, default=0)
    parser.add_argument("--write_label_templates", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min_reward_for_sft", type=float, default=0.75)
    parser.add_argument("--top_fraction", type=float, default=1.0)
    parser.add_argument("--keep_terminal_stop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min_pair_chosen_reward", type=float, default=0.75)
    parser.add_argument("--preference_margin", type=float, default=1.0)
    parser.add_argument("--assume_terminal_stop_success", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--w_execution", type=float, default=0.8)
    parser.add_argument("--w_safety", type=float, default=1.2)
    parser.add_argument("--w_subgoal", type=float, default=1.0)
    parser.add_argument("--w_match", type=float, default=0.7)
    parser.add_argument("--w_anchor", type=float, default=0.4)
    parser.add_argument("--w_handoff", type=float, default=1.2)
    parser.add_argument("--step_cost", type=float, default=0.02)
    parser.add_argument("--subgoal_done_bonus", type=float, default=0.5)
    parser.add_argument("--failure_penalty", type=float, default=0.6)

    parser.add_argument("--forward_error_scale_m", type=float, default=0.15)
    parser.add_argument("--forward_yaw_error_scale_deg", type=float, default=12.0)
    parser.add_argument("--lateral_error_scale_m", type=float, default=0.12)
    parser.add_argument("--turn_error_scale_deg", type=float, default=12.0)
    parser.add_argument("--turn_translation_scale_m", type=float, default=0.12)
    parser.add_argument("--stop_drift_scale", type=float, default=0.20)
    parser.add_argument("--anchor_visible_bonus", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotations_path = args.source_data_root / "annotations.json"
    source_train = args.source_data_root / "train"
    if not annotations_path.is_file():
        raise FileNotFoundError(f"Missing source annotations: {annotations_path}")
    if not source_train.is_dir():
        raise FileNotFoundError(f"Missing source train image folder: {source_train}")

    samples = read_json(annotations_path)
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{annotations_path} must contain a non-empty JSON list")

    raw_sessions = discover_raw_sessions(args.raw_sessions_root)
    plan_map = load_path_map(args.session_plan_map, ["ground_plan", "plan", "path"])
    label_map = load_path_map(args.stage_label_map, ["labels", "stage_labels", "path"])

    label_template_map: Dict[str, str] = {}
    if args.write_label_templates:
        label_template_map = write_label_templates(samples, args.output_root / "label_templates")
        write_json(args.output_root / "stage_label_map_template.json", label_template_map)

    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[dataset_key(sample)].append(sample)

    final_command_id_by_session = {
        session: max(command_id(sample) for sample in items) for session, items in grouped.items()
    }
    plans_by_session = {
        session: load_ground_plan(lookup_keys_for_sample(items[0]), raw_sessions, plan_map, args.default_ground_plan)
        for session, items in grouped.items()
    }
    plan_lookup_keys_by_session = {
        session: lookup_keys_for_sample(items[0])
        for session, items in grouped.items()
    }
    labels_by_session: Dict[str, Tuple[Dict[str, Any], Dict[int, Dict[str, Any]], Optional[Path]]] = {}
    for session, items in grouped.items():
        labels_by_session[session] = load_stage_labels(lookup_keys_for_sample(items[0]), raw_sessions, label_map)
    label_stats: Counter = Counter()
    label_stats["sessions_with_label_file"] = sum(
        1 for _, _, label_path in labels_by_session.values() if label_path is not None
    )
    label_stats["sessions_with_ground_plan"] = sum(1 for plan in plans_by_session.values() if plan is not None)

    scored: List[Dict[str, Any]] = []
    action_stats: Counter = Counter()
    for sample in samples:
        session = dataset_key(sample)
        episode_label, step_labels, label_path = labels_by_session[session]
        label = step_labels.get(command_id(sample), {})
        if label:
            label_stats["steps_with_labels"] += 1
        else:
            label_stats["steps_without_labels"] += 1

        plan = plans_by_session.get(session)
        reward, components, notes = compute_reward(
            sample,
            label,
            episode_label,
            final_command_id_by_session[session],
            args,
        )
        action_stats[action_kind(sample)] += 1
        prompt = compact_plan_instruction(str(sample.get("q", "")), plan, label, args)
        transition = build_transition(sample, reward, components, label, episode_label, plan, notes)
        transition["meta"]["ssrl_dataset_key"] = session
        transition["meta"]["ssrl_lookup_keys"] = plan_lookup_keys_by_session.get(session, [])
        scored.append(
            {
                "sample": sample,
                "prompt": prompt,
                "reward": reward,
                "components": components,
                "label": label,
                "episode_label": episode_label,
                "transition": transition,
                "notes": notes,
            }
        )

    selected = select_high_reward(
        scored,
        min_reward=args.min_reward_for_sft,
        top_fraction=args.top_fraction,
        keep_terminal_stop=args.keep_terminal_stop,
    )

    sft_samples: List[Dict[str, Any]] = []
    for item in selected:
        sample = dict(item["sample"])
        sample["q"] = item["prompt"]
        sample["meta"] = {
            **dict(sample.get("meta", {})),
            "ssrl_reward": item["reward"],
            "ssrl_reward_components": item["components"],
            "ssrl_label": item["label"],
            "ssrl_notes": item["notes"],
        }
        sft_samples.append(sample)

    preference_pairs = [
        build_preference_pair(
            item["sample"],
            item["prompt"],
            item["reward"],
            item["components"],
            item["label"],
            args,
        )
        for item in scored
        if float(item["reward"]) >= args.min_pair_chosen_reward
        and "unsafe_or_timeout" not in item.get("notes", [])
    ]

    transitions_path = args.output_root / "transitions.jsonl"
    pairs_path = args.output_root / "preference_pairs.jsonl"
    sft_root = args.output_root / "sft_high_reward"
    sft_annotations_path = sft_root / "annotations.json"

    write_jsonl(transitions_path, (item["transition"] for item in scored))
    write_jsonl(pairs_path, preference_pairs)
    write_json(sft_annotations_path, sft_samples)
    frame_stats = materialize_sft_dataset(sft_samples, source_train, sft_root, args.image_mode)

    rewards = [float(item["reward"]) for item in scored]
    selected_rewards = [float(item["reward"]) for item in selected]
    summary = {
        "schema_version": "realnav_ssrl_summary_v1",
        "source_data_root": str(args.source_data_root),
        "raw_sessions_root": str(args.raw_sessions_root),
        "output_root": str(args.output_root),
        "num_source_samples": len(samples),
        "num_sessions": len(grouped),
        "num_transitions": len(scored),
        "num_preference_pairs": len(preference_pairs),
        "num_sft_high_reward_samples": len(sft_samples),
        "reward": reward_summary(rewards),
        "selected_reward": reward_summary(selected_rewards),
        "action_stats": dict(action_stats),
        "label_stats": dict(label_stats),
        "frame_stats": dict(frame_stats),
        "plan_conditioned_prompt": args.plan_conditioned_prompt,
        "min_reward_for_sft": args.min_reward_for_sft,
        "top_fraction": args.top_fraction,
        "weights": {
            "execution": args.w_execution,
            "safety": args.w_safety,
            "subgoal": args.w_subgoal,
            "expected_observation_match": args.w_match,
            "visual_anchor": args.w_anchor,
            "handoff": args.w_handoff,
            "step_cost": args.step_cost,
        },
        "outputs": {
            "transitions": str(transitions_path),
            "preference_pairs": str(pairs_path),
            "sft_high_reward": str(sft_root),
            "label_templates": str(args.output_root / "label_templates"),
            "stage_label_map_template": str(args.output_root / "stage_label_map_template.json"),
        },
    }
    write_json(args.output_root / "ssrl_summary.json", summary)

    print(f"[SSRL] transitions: {transitions_path} ({len(scored)})")
    print(f"[SSRL] preference pairs: {pairs_path} ({len(preference_pairs)})")
    print(f"[SSRL] high-reward SFT: {sft_annotations_path} ({len(sft_samples)})")
    print(f"[SSRL] summary: {args.output_root / 'ssrl_summary.json'}")
    if frame_stats.get("missing_frame", 0):
        print(f"[WARN] Missing frames while materializing SFT data: {frame_stats['missing_frame']}")
    if label_stats.get("steps_without_labels", 0):
        print(
            "[WARN] Some steps have no SSRL stage labels; reward used execution/safety fallback. "
            f"Templates are in {args.output_root / 'label_templates'}"
        )


if __name__ == "__main__":
    main()
