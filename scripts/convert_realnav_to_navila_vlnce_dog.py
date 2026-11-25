"""Convert Go2 keyboard-step demonstrations to NaVILA SFT annotations.

Each commands.csv row describes an action that was executed first and an image
captured after that action.  Therefore, for action j, the model's current
observation is the previous post-action image (or initial_observation.json for
action 0).  Future/post-action images are metadata only and never leak into the
input context.
"""

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


STOP_TEXT = "I think I should stop because I have finished the instruction."
SUPPORTED_COMMANDS = {"forward", "turn_left", "turn_right", "stop"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def as_float(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def as_bool(row: dict, key: str) -> bool:
    return str(row.get(key, "0")).strip().lower() in {"1", "true", "yes", "y"}


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def load_commands(session_dir: Path) -> List[dict]:
    csv_path = session_dir / "commands.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: int(row["command_id"]))
    return rows


def resolve_image(session_dir: Path, relative_path: str) -> Path:
    path = session_dir / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing image: {path}")
    return path


def load_initial_observation(session_dir: Path) -> Optional[str]:
    metadata_path = session_dir / "initial_observation.json"
    if not metadata_path.is_file():
        return None
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    relative_path = str(data.get("image_file", "")).strip()
    if not relative_path:
        raise ValueError(f"{metadata_path} has no image_file")
    resolve_image(session_dir, relative_path)
    return relative_path


def load_instruction_map(path: Optional[Path]) -> Dict[str, str]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("--instruction_map must be a JSON object: session -> instruction")
    return {str(key): str(value).strip() for key, value in data.items() if str(value).strip()}


def resolve_instruction(session_dir: Path, instruction_map: Dict[str, str], fallback: str) -> str:
    if session_dir.name in instruction_map:
        return instruction_map[session_dir.name]
    instruction_path = session_dir / "instruction.txt"
    if instruction_path.is_file():
        instruction = instruction_path.read_text(encoding="utf-8").strip()
        if instruction:
            return instruction
    if fallback.strip():
        return fallback.strip()
    raise ValueError(
        f"No instruction for {session_dir.name}. Add instruction.txt or pass --instruction_text/--instruction_map."
    )


def validate_action(row: dict, args: argparse.Namespace) -> Tuple[bool, str]:
    command = row.get("command", "").strip()
    if command not in SUPPORTED_COMMANDS:
        return False, "unsupported_command"
    if as_bool(row, "timed_out") and not args.include_timed_out:
        return False, "timed_out"

    if command == "stop":
        return True, "ok"

    measured_forward = as_float(row, "measured_forward_m")
    measured_yaw_deg = math.degrees(as_float(row, "measured_yaw_rad"))
    if "measured_yaw_deg" in row and str(row["measured_yaw_deg"]).strip():
        measured_yaw_deg = as_float(row, "measured_yaw_deg")

    if command == "forward":
        target_m = abs(as_float(row, "target", args.atomic_forward_m))
        if abs(measured_forward - target_m) > args.forward_tolerance_m:
            return False, "bad_forward_distance"
        if abs(measured_yaw_deg) > args.forward_max_abs_yaw_deg:
            return False, "bad_forward_yaw"
        return True, "ok"

    target_deg = math.degrees(as_float(row, "target"))
    if abs(measured_yaw_deg - target_deg) > args.turn_tolerance_deg:
        return False, "bad_turn_angle"
    if abs(measured_forward) > args.turn_max_abs_forward_m:
        return False, "bad_turn_translation"
    return True, "ok"


def uniform_navila_context(observation_paths: Sequence[str], current_index: int, num_frames: int) -> List[str]:
    """Sample full available history; the NaVILA loader pads missing slots with black frames."""
    if current_index < 0 or current_index >= len(observation_paths):
        raise IndexError(f"Invalid current observation index: {current_index}")
    if num_frames < 2:
        raise ValueError("num_video_frames must be at least 2")

    available = list(observation_paths[: current_index + 1])
    if len(available) <= num_frames:
        return available

    history_slots = num_frames - 1
    latest_index = len(available) - 1
    selected = [int(slot * latest_index / history_slots) for slot in range(history_slots)]
    return [available[index] for index in selected] + [available[-1]]


def choose_chunk_steps(max_run: int, session_name: str, action_index: int, policy: str) -> int:
    max_run = min(3, max_run)
    if policy == "shortest":
        return 1
    if policy == "longest":
        return max_run
    offset = sum(ord(char) for char in session_name) % 3
    preferred = 1 + ((offset + action_index) % 3)
    return min(preferred, max_run)


def command_run_length(rows: Sequence[dict], valid: Sequence[bool], start: int) -> int:
    command = rows[start]["command"]
    if command == "stop":
        return 1
    run = 0
    for index in range(start, min(len(rows), start + 3)):
        if not valid[index] or rows[index]["command"] != command:
            break
        run += 1
    return run


def action_text(rows: Sequence[dict], start: int, steps: int) -> Tuple[str, str, float]:
    command = rows[start]["command"]
    if command == "stop":
        return STOP_TEXT, "stop", 0.0
    if command == "forward":
        target_m = sum(abs(as_float(rows[index], "target")) for index in range(start, start + steps))
        return f"The next action is move forward {int(round(target_m * 100))} cm.", "forward", target_m

    target_deg = sum(abs(math.degrees(as_float(rows[index], "target"))) for index in range(start, start + steps))
    direction = "left" if command == "turn_left" else "right"
    return f"The next action is turn {direction} {int(round(target_deg))} degree.", "turn", target_deg


def aggregate_pose_delta(rows: Sequence[dict], start: int, steps: int) -> Tuple[float, float, float]:
    first = rows[start]
    last = rows[start + steps - 1]
    x0, y0, yaw0 = as_float(first, "start_x_m"), as_float(first, "start_y_m"), as_float(first, "start_yaw_rad")
    x1, y1, yaw1 = as_float(last, "end_x_m"), as_float(last, "end_y_m"), as_float(last, "end_yaw_rad")
    dx_world, dy_world = x1 - x0, y1 - y0
    forward = math.cos(yaw0) * dx_world + math.sin(yaw0) * dy_world
    lateral = -math.sin(yaw0) * dx_world + math.cos(yaw0) * dy_world
    return forward, lateral, math.degrees(wrap_to_pi(yaw1 - yaw0))


def copy_or_link(source: Path, destination: Path, mode: str) -> None:
    if destination.exists() or destination.is_symlink():
        return
    ensure_dir(destination.parent)
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        destination.symlink_to(source.resolve())


def materialize_context(
    session_dir: Path,
    session_name: str,
    context_paths: Sequence[str],
    output_train: Path,
    image_mode: str,
) -> List[str]:
    output_paths: List[str] = []
    for relative_path in context_paths:
        source = resolve_image(session_dir, relative_path)
        output_relative = f"{session_name}/{source.name}"
        copy_or_link(source, output_train / output_relative, image_mode)
        output_paths.append(output_relative)
    return output_paths


def build_session(
    session_dir: Path,
    output_train: Path,
    args: argparse.Namespace,
    instruction_map: Dict[str, str],
) -> Tuple[List[dict], Counter, dict]:
    rows = load_commands(session_dir)
    if not rows:
        return [], Counter({"empty_session": 1}), {}

    for row in rows:
        resolve_image(session_dir, row["image_file"])
    initial_observation = load_initial_observation(session_dir)
    instruction = resolve_instruction(session_dir, instruction_map, args.instruction_text)

    # observations[k] is the current observation for action k when an initial
    # frame exists.  Without it, observations[0] is post-action-0 and action 0
    # must be dropped; observations[k-1] is current for action k.
    if initial_observation is not None:
        observations = [initial_observation] + [row["image_file"] for row in rows]
        first_action_index = 0
    else:
        observations = [row["image_file"] for row in rows]
        first_action_index = 1

    validation = [validate_action(row, args) for row in rows]
    valid_flags = [item[0] for item in validation]
    stats: Counter = Counter()
    if initial_observation is None:
        stats["dropped_first_action_without_initial_observation"] += 1
    for valid, reason in validation:
        if not valid:
            stats[f"filtered_{reason}"] += 1

    samples: List[dict] = []
    session_name = session_dir.name
    sample_manifest: List[dict] = []

    for action_index in range(first_action_index, len(rows)):
        row = rows[action_index]
        if not valid_flags[action_index]:
            continue

        current_observation_index = action_index if initial_observation is not None else action_index - 1
        run_length = command_run_length(rows, valid_flags, action_index)
        if run_length == 0:
            continue
        chunk_steps = choose_chunk_steps(run_length, session_name, action_index, args.chunk_policy)
        if row["command"] == "stop":
            chunk_steps = 1

        context_source_paths = uniform_navila_context(
            observations,
            current_observation_index,
            args.num_video_frames,
        )
        frame_paths = materialize_context(
            session_dir,
            session_name,
            context_source_paths,
            output_train,
            args.image_mode,
        )
        text, action_kind, target_value = action_text(rows, action_index, chunk_steps)
        forward, lateral, yaw_deg = aggregate_pose_delta(rows, action_index, chunk_steps)
        future_row = rows[action_index + chunk_steps - 1]

        sample = {
            "video_id": session_name,
            "frames": frame_paths,
            "q": instruction,
            "a": text,
            "meta": {
                "session": session_name,
                "history_mode": "uniform_full_action_keyframe_history",
                "source_command_id": int(row["command_id"]),
                "source_command": row["command"],
                "atomic_steps": chunk_steps,
                "target_value": round(target_value, 6),
                "history_image_files": context_source_paths[:-1],
                "current_image_file": context_source_paths[-1],
                "future_image_file": future_row["image_file"],
                "delta_forward_m": round(forward, 4),
                "delta_lateral_m": round(lateral, 4),
                "delta_yaw_deg": round(yaw_deg, 3),
                "timed_out": any(as_bool(rows[index], "timed_out") for index in range(action_index, action_index + chunk_steps)),
            },
        }
        samples.append(sample)
        stats[action_kind] += 1
        stats[f"chunk_{chunk_steps}"] += 1
        sample_manifest.append(sample["meta"])

    manifest = {
        "session": session_name,
        "instruction": instruction,
        "commands_csv": str(session_dir / "commands.csv"),
        "has_initial_observation": initial_observation is not None,
        "initial_observation": initial_observation,
        "num_commands": len(rows),
        "num_samples": len(samples),
        "validation": [
            {
                "command_id": int(row["command_id"]),
                "command": row["command"],
                "valid": valid,
                "reason": reason,
            }
            for row, (valid, reason) in zip(rows, validation)
        ],
        "samples": sample_manifest,
        "stats": dict(stats),
    }
    return samples, stats, manifest


def discover_sessions(input_root: Path) -> List[Path]:
    return sorted({path.parent for path in input_root.rglob("commands.csv")})


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build NaVILA SFT data directly from Go2 commands.csv logs")
    parser.add_argument("--input_root", type=Path, default=repo_root / "data_dog")
    parser.add_argument("--output_root", type=Path, default=repo_root / "data_dog" / "NaVILA-RealNav-Dog")
    parser.add_argument("--num_video_frames", type=int, default=8)
    parser.add_argument("--chunk_policy", choices=["balanced", "shortest", "longest"], default="balanced")
    parser.add_argument("--image_mode", choices=["copy", "symlink"], default="symlink")
    parser.add_argument("--instruction_map", type=Path, default=None)
    parser.add_argument("--instruction_text", type=str, default="")
    parser.add_argument("--include_timed_out", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--atomic_forward_m", type=float, default=0.25)
    parser.add_argument("--forward_tolerance_m", type=float, default=0.06)
    parser.add_argument("--forward_max_abs_yaw_deg", type=float, default=8.0)
    parser.add_argument("--turn_tolerance_deg", type=float, default=5.0)
    parser.add_argument("--turn_max_abs_forward_m", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions = discover_sessions(args.input_root)
    if not sessions:
        raise FileNotFoundError(f"No commands.csv found under {args.input_root}")

    output_train = args.output_root / "train"
    manifest_dir = args.output_root / "manifests"
    ensure_dir(output_train)
    ensure_dir(manifest_dir)
    instruction_map = load_instruction_map(args.instruction_map)

    all_samples: List[dict] = []
    overall_stats: Counter = Counter()
    session_summaries: List[dict] = []
    for session_dir in sessions:
        try:
            samples, stats, manifest = build_session(session_dir, output_train, args, instruction_map)
        except Exception as error:
            print(f"[Session] {session_dir.name}: failed: {error}")
            overall_stats["failed_session"] += 1
            continue

        all_samples.extend(samples)
        overall_stats.update(stats)
        session_summaries.append(
            {
                "session": session_dir.name,
                "num_commands": manifest["num_commands"],
                "num_samples": manifest["num_samples"],
                "has_initial_observation": manifest["has_initial_observation"],
                "stats": manifest["stats"],
            }
        )
        (manifest_dir / f"{session_dir.name}.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[Session] {session_dir.name}: commands={manifest['num_commands']}, "
            f"samples={len(samples)}, initial={manifest['has_initial_observation']}, stats={dict(stats)}"
        )

    annotations_path = args.output_root / "annotations.json"
    if not all_samples:
        raise RuntimeError(
            "No training samples were generated. Check commands.csv quality and provide instruction.txt, "
            "--instruction_text, or --instruction_map."
        )
    annotations_path.write_text(json.dumps(all_samples, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "converter": Path(__file__).name,
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "history_mode": "uniform_full_action_keyframe_history",
        "num_video_frames": args.num_video_frames,
        "chunk_policy": args.chunk_policy,
        "num_sessions": len(session_summaries),
        "num_samples": len(all_samples),
        "action_stats": dict(overall_stats),
        "sessions": session_summaries,
    }
    (args.output_root / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done: {annotations_path}")
    print(f"Done: {args.output_root / 'conversion_summary.json'}")


if __name__ == "__main__":
    main()
