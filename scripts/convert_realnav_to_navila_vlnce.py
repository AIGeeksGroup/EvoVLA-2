import argparse
import json
import math
import shutil
from collections import Counter
from pathlib import Path


FORWARD_TARGETS_M = (0.25, 0.50, 0.75)
TURN_TARGETS_DEG = (15.0, 30.0, 45.0)


def wrap_to_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_float_list(text: str):
    return tuple(float(x.strip()) for x in text.split(",") if x.strip())


def parse_trajectory_file(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            frame_id = int(parts[0])
            x = float(parts[1])
            y = float(parts[2])
            yaw = float(parts[3])
            rows.append((frame_id, x, y, yaw))
    rows.sort(key=lambda x: x[0])
    return rows


def find_trajectory_file(session_dir: Path) -> Path:
    files = sorted(session_dir.glob("trajectory_*.txt"))
    if not files:
        raise FileNotFoundError(f"No trajectory file found in {session_dir}")
    return files[0]


def find_image_path(images_dir: Path, frame_id: int) -> Path:
    return images_dir / f"{frame_id:06d}.jpg"


def to_local_delta(x0: float, y0: float, yaw0: float, x1: float, y1: float, yaw1: float):
    dx_w = x1 - x0
    dy_w = y1 - y0
    d_forward = math.cos(yaw0) * dx_w + math.sin(yaw0) * dy_w
    d_lateral = -math.sin(yaw0) * dx_w + math.cos(yaw0) * dy_w
    d_yaw = wrap_to_pi(yaw1 - yaw0)
    return d_forward, d_lateral, d_yaw


def norm_xy(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.hypot(x1 - x0, y1 - y0)


def turn_action_text(direction: str, turn_deg: int) -> str:
    return f"The next action is turn {direction} {turn_deg} degree."


def forward_action_text(forward_cm: int) -> str:
    return f"The next action is move forward {forward_cm} cm."


def quantize_turn_action(d_yaw_deg: float):
    turn_mag = abs(d_yaw_deg)
    if turn_mag < 12.0:
        return None
    if turn_mag < 22.5:
        turn_deg = 15
    elif turn_mag < 37.5:
        turn_deg = 30
    else:
        turn_deg = 45

    if d_yaw_deg > 0:
        return turn_action_text("left", turn_deg)
    return turn_action_text("right", turn_deg)


def quantize_forward_action(d_forward: float):
    if d_forward < 0.15:
        return None
    if d_forward < 0.375:
        forward_cm = 25
    elif d_forward < 0.625:
        forward_cm = 50
    else:
        forward_cm = 75
    return forward_action_text(forward_cm)


def action_text_from_delta(
    d_forward: float,
    d_lateral: float,
    d_yaw_rad: float,
    dist_to_goal: float,
    goal_yaw_error_deg: float,
    stop_dist: float,
    turn_deg: float,
    max_lateral_m: float,
    backward_tol: float,
):
    d_yaw_deg = math.degrees(d_yaw_rad)
    if dist_to_goal <= stop_dist and goal_yaw_error_deg <= turn_deg:
        return "I think I should stop because I have finished the instruction.", d_yaw_deg, "stop"

    if d_forward < backward_tol:
        return None, d_yaw_deg, "filtered_backward"
    if abs(d_lateral) > max_lateral_m:
        return None, d_yaw_deg, "filtered_lateral"

    turn_action = quantize_turn_action(d_yaw_deg)
    forward_action = quantize_forward_action(d_forward)
    is_turn_dominant = abs(d_yaw_deg) >= turn_deg and d_forward < 0.20

    if turn_action and forward_action and not is_turn_dominant:
        return None, d_yaw_deg, "filtered_mixed"
    if turn_action and is_turn_dominant:
        return turn_action, d_yaw_deg, "turn"
    if forward_action:
        return forward_action, d_yaw_deg, "forward"
    if turn_action:
        return turn_action, d_yaw_deg, "turn"

    return None, d_yaw_deg, "filtered_small_motion"


def select_future_by_target_motion(
    valid,
    anchor_idx: int,
    stop_dist: float,
    turn_deg: float,
    max_lateral_m: float,
    backward_tol: float,
    max_future_steps: int,
    forward_targets_m,
    turn_targets_deg,
    forward_match_tol: float,
    turn_match_tol: float,
):
    cur = valid[anchor_idx]
    _, x0, y0, yaw0 = cur
    goal_frame = valid[-1]
    _, goal_x, goal_y, goal_yaw = goal_frame
    dist_to_goal = norm_xy(x0, y0, goal_x, goal_y)
    goal_yaw_error_deg = abs(math.degrees(wrap_to_pi(goal_yaw - yaw0)))
    if dist_to_goal <= stop_dist and goal_yaw_error_deg <= turn_deg:
        return {
            "future": cur,
            "action_text": "I think I should stop because I have finished the instruction.",
            "action_kind": "stop",
            "d_forward": 0.0,
            "d_lateral": 0.0,
            "d_yaw_deg": 0.0,
            "dist_to_goal": dist_to_goal,
            "goal_yaw_error_deg": goal_yaw_error_deg,
            "selection_mode": "goal_stop",
            "target_value": 0.0,
        }

    best = None
    search_end = min(len(valid), anchor_idx + max_future_steps + 1)
    for future_idx in range(anchor_idx + 1, search_end):
        fut = valid[future_idx]
        _, x1, y1, yaw1 = fut
        d_forward, d_lateral, d_yaw = to_local_delta(x0, y0, yaw0, x1, y1, yaw1)
        d_yaw_deg = math.degrees(d_yaw)

        if d_forward < backward_tol:
            continue
        if abs(d_lateral) > max_lateral_m:
            continue

        for target_m in forward_targets_m:
            if d_forward < max(0.15, target_m - forward_match_tol):
                continue
            if abs(d_yaw_deg) >= turn_deg:
                continue
            score = abs(d_forward - target_m) + 0.01 * (future_idx - anchor_idx)
            candidate = {
                "future": fut,
                "action_text": forward_action_text(int(round(target_m * 100))),
                "action_kind": "forward",
                "d_forward": d_forward,
                "d_lateral": d_lateral,
                "d_yaw_deg": d_yaw_deg,
                "dist_to_goal": dist_to_goal,
                "goal_yaw_error_deg": goal_yaw_error_deg,
                "selection_mode": "target_motion",
                "target_value": target_m,
                "score": score,
            }
            if best is None or candidate["score"] < best["score"]:
                best = candidate

        for target_deg in turn_targets_deg:
            if abs(d_yaw_deg) < max(12.0, target_deg - turn_match_tol):
                continue
            if d_forward >= 0.20:
                continue
            direction = "left" if d_yaw_deg > 0 else "right"
            score = abs(abs(d_yaw_deg) - target_deg) + 0.1 * (future_idx - anchor_idx)
            candidate = {
                "future": fut,
                "action_text": turn_action_text(direction, int(round(target_deg))),
                "action_kind": "turn",
                "d_forward": d_forward,
                "d_lateral": d_lateral,
                "d_yaw_deg": d_yaw_deg,
                "dist_to_goal": dist_to_goal,
                "goal_yaw_error_deg": goal_yaw_error_deg,
                "selection_mode": "target_motion",
                "target_value": target_deg,
                "score": score,
            }
            if best is None or candidate["score"] < best["score"]:
                best = candidate

    if best is None:
        return None
    best.pop("score", None)
    return best


def select_future_by_horizon(
    valid,
    anchor_idx: int,
    horizon_steps: int,
    stop_dist: float,
    turn_deg: float,
    max_lateral_m: float,
    backward_tol: float,
):
    cur = valid[anchor_idx]
    fut = valid[anchor_idx + horizon_steps]
    _, x0, y0, yaw0 = cur
    _, x1, y1, yaw1 = fut
    _, goal_x, goal_y, goal_yaw = valid[-1]
    d_forward, d_lateral, d_yaw = to_local_delta(x0, y0, yaw0, x1, y1, yaw1)
    dist_to_goal = norm_xy(x0, y0, goal_x, goal_y)
    goal_yaw_error_deg = abs(math.degrees(wrap_to_pi(goal_yaw - yaw0)))
    action_text, d_yaw_deg, action_kind = action_text_from_delta(
        d_forward=d_forward,
        d_lateral=d_lateral,
        d_yaw_rad=d_yaw,
        dist_to_goal=dist_to_goal,
        goal_yaw_error_deg=goal_yaw_error_deg,
        stop_dist=stop_dist,
        turn_deg=turn_deg,
        max_lateral_m=max_lateral_m,
        backward_tol=backward_tol,
    )
    if action_text is None:
        return {
            "future": fut,
            "action_text": None,
            "action_kind": action_kind,
            "d_forward": d_forward,
            "d_lateral": d_lateral,
            "d_yaw_deg": d_yaw_deg,
            "dist_to_goal": dist_to_goal,
            "goal_yaw_error_deg": goal_yaw_error_deg,
            "selection_mode": "fixed_horizon",
            "target_value": float(horizon_steps),
        }
    return {
        "future": fut,
        "action_text": action_text,
        "action_kind": action_kind,
        "d_forward": d_forward,
        "d_lateral": d_lateral,
        "d_yaw_deg": d_yaw_deg,
        "dist_to_goal": dist_to_goal,
        "goal_yaw_error_deg": goal_yaw_error_deg,
        "selection_mode": "fixed_horizon",
        "target_value": float(horizon_steps),
    }


def copy_or_link(src: Path, dst: Path, mode: str) -> None:
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        dst.symlink_to(src)
    else:
        raise ValueError(f"Unknown image mode: {mode}")


def build_samples_for_session(
    session_dir: Path,
    out_train_root: Path,
    image_mode: str,
    history_len: int,
    sample_stride: int,
    horizon_steps: int,
    label_mode: str,
    stop_dist: float,
    turn_deg: float,
    instruction_text: str,
    max_lateral_m: float,
    backward_tol: float,
    dedupe_stop_stride: int,
    max_future_steps: int,
    forward_targets_m,
    turn_targets_deg,
    forward_match_tol: float,
    turn_match_tol: float,
):
    instruction_text = instruction_text.strip()
    images_dir = session_dir / "images"
    if not images_dir.exists():
        return [], Counter()

    traj_file = find_trajectory_file(session_dir)
    traj_rows = parse_trajectory_file(traj_file)
    min_required = history_len + max(1, horizon_steps)
    if len(traj_rows) <= min_required:
        return [], Counter()

    session_name = session_dir.name
    ensure_dir(out_train_root / session_name)

    valid = []
    for row in traj_rows:
        if find_image_path(images_dir, row[0]).exists():
            valid.append(row)

    samples = []
    stats = Counter()
    if len(valid) <= min_required:
        return samples, stats

    last_stop_anchor = None
    upper_bound = len(valid) - (horizon_steps if label_mode == "fixed_horizon" else 1)
    for i in range(history_len - 1, upper_bound, sample_stride):
        hist = valid[i - history_len + 1 : i + 1]
        frame_rel_paths = []
        for frame_id, _, _, _ in hist:
            src_img = find_image_path(images_dir, frame_id)
            rel_path = f"{session_name}/frame_{frame_id}.jpg"
            dst_img = out_train_root / rel_path
            copy_or_link(src_img, dst_img, image_mode)
            frame_rel_paths.append(rel_path)

        if label_mode == "target_motion":
            selected = select_future_by_target_motion(
                valid=valid,
                anchor_idx=i,
                stop_dist=stop_dist,
                turn_deg=turn_deg,
                max_lateral_m=max_lateral_m,
                backward_tol=backward_tol,
                max_future_steps=max_future_steps,
                forward_targets_m=forward_targets_m,
                turn_targets_deg=turn_targets_deg,
                forward_match_tol=forward_match_tol,
                turn_match_tol=turn_match_tol,
            )
            if selected is None:
                stats["filtered_no_target"] += 1
                continue
        else:
            selected = select_future_by_horizon(
                valid=valid,
                anchor_idx=i,
                horizon_steps=horizon_steps,
                stop_dist=stop_dist,
                turn_deg=turn_deg,
                max_lateral_m=max_lateral_m,
                backward_tol=backward_tol,
            )

        action_text = selected["action_text"]
        action_kind = selected["action_kind"]
        if action_text is None:
            stats[action_kind] += 1
            continue
        cur = valid[i]
        fut = selected["future"]
        if action_kind == "stop":
            if last_stop_anchor is not None and cur[0] - last_stop_anchor < dedupe_stop_stride:
                stats["filtered_duplicate_stop"] += 1
                continue
            last_stop_anchor = cur[0]

        sample = {
            "video_id": session_name,
            "frames": frame_rel_paths,
            "q": instruction_text,
            "a": action_text,
            "meta": {
                "session": session_name,
                "anchor_frame_id": cur[0],
                "future_frame_id": fut[0],
                "delta_forward_m": round(selected["d_forward"], 4),
                "delta_lateral_m": round(selected["d_lateral"], 4),
                "delta_yaw_deg": round(selected["d_yaw_deg"], 3),
                "distance_to_goal_m": round(selected["dist_to_goal"], 4),
                "goal_yaw_error_deg": round(selected["goal_yaw_error_deg"], 3),
                "horizon_steps": horizon_steps,
                "label_mode": label_mode,
                "selection_mode": selected["selection_mode"],
                "target_value": selected["target_value"],
            },
        }
        samples.append(sample)
        stats[action_kind] += 1

    return samples, stats


def parse_args():
    parser = argparse.ArgumentParser(description="Convert real-robot 10Hz data to NaVILA vlnce training format")
    parser.add_argument("--input_root", type=Path, default=Path("dataset/navigation_raw_data"))
    parser.add_argument("--output_root", type=Path, default=Path("dataset/NaVILA-RealNav"))
    parser.add_argument("--history_len", type=int, default=8, help="Number of historical frames per sample")
    parser.add_argument("--sample_stride", type=int, default=3, help="Frame stride between adjacent samples")
    parser.add_argument("--label_mode", type=str, choices=["target_motion", "fixed_horizon"], default="target_motion")
    parser.add_argument("--horizon_steps", type=int, default=5, help="Used only in fixed_horizon mode")
    parser.add_argument("--max_future_steps", type=int, default=40, help="Search horizon for target_motion mode")
    parser.add_argument("--forward_targets_m", type=str, default=",".join(str(x) for x in FORWARD_TARGETS_M))
    parser.add_argument("--turn_targets_deg", type=str, default=",".join(str(int(x)) for x in TURN_TARGETS_DEG))
    parser.add_argument("--forward_match_tol", type=float, default=0.08)
    parser.add_argument("--turn_match_tol", type=float, default=8.0)
    parser.add_argument("--stop_dist", type=float, default=0.35, help="Goal stop threshold in meters")
    parser.add_argument("--turn_deg", type=float, default=12.0, help="Turn threshold in degrees")
    parser.add_argument("--max_lateral_m", type=float, default=0.20, help="Filter samples with excessive lateral drift")
    parser.add_argument("--backward_tol", type=float, default=-0.05, help="Filter backward-like motion")
    parser.add_argument("--dedupe_stop_stride", type=int, default=15)
    parser.add_argument("--image_mode", type=str, choices=["copy", "symlink"], default="copy")
    parser.add_argument("--instruction_text", type=str, default="Navigate to the cabinet and stop in front of it.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_root = args.input_root
    output_root = args.output_root
    forward_targets_m = parse_float_list(args.forward_targets_m)
    turn_targets_deg = parse_float_list(args.turn_targets_deg)

    ensure_dir(output_root)
    out_train_root = output_root / "train"
    ensure_dir(out_train_root)

    sessions = [d for d in sorted(input_root.iterdir()) if d.is_dir() and d.name[:2].isdigit()]
    all_samples = []
    overall_stats = Counter()

    for session_dir in sessions:
        session_samples, session_stats = build_samples_for_session(
            session_dir=session_dir,
            out_train_root=out_train_root,
            image_mode=args.image_mode,
            history_len=args.history_len,
            sample_stride=args.sample_stride,
            horizon_steps=args.horizon_steps,
            label_mode=args.label_mode,
            stop_dist=args.stop_dist,
            turn_deg=args.turn_deg,
            instruction_text=args.instruction_text,
            max_lateral_m=args.max_lateral_m,
            backward_tol=args.backward_tol,
            dedupe_stop_stride=args.dedupe_stop_stride,
            max_future_steps=args.max_future_steps,
            forward_targets_m=forward_targets_m,
            turn_targets_deg=turn_targets_deg,
            forward_match_tol=args.forward_match_tol,
            turn_match_tol=args.turn_match_tol,
        )
        all_samples.extend(session_samples)
        overall_stats.update(session_stats)
        print(f"[Session] {session_dir.name}: {len(session_samples)} samples | {dict(session_stats)}")

    ann_path = output_root / "annotations.json"
    with ann_path.open("w", encoding="utf-8") as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)

    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "num_sessions": len(sessions),
        "num_samples": len(all_samples),
        "history_len": args.history_len,
        "sample_stride": args.sample_stride,
        "label_mode": args.label_mode,
        "horizon_steps": args.horizon_steps,
        "max_future_steps": args.max_future_steps,
        "forward_targets_m": forward_targets_m,
        "turn_targets_deg": turn_targets_deg,
        "forward_match_tol": args.forward_match_tol,
        "turn_match_tol": args.turn_match_tol,
        "image_mode": args.image_mode,
        "instruction_text": args.instruction_text,
        "stop_dist": args.stop_dist,
        "turn_deg": args.turn_deg,
        "max_lateral_m": args.max_lateral_m,
        "backward_tol": args.backward_tol,
        "dedupe_stop_stride": args.dedupe_stop_stride,
        "action_stats": dict(overall_stats),
    }
    summary_path = output_root / "conversion_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Done. annotations: {ann_path}")
    print(f"Done. summary: {summary_path}")


if __name__ == "__main__":
    main()
