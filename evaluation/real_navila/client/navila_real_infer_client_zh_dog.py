"""Closed-loop NaVILA inference client for a Unitree Go2.

The VLA predicts one macro action (25/50/75 cm or 15/30/45 degrees).  This
client executes it as 25 cm / 15 degree atomic commands using the same
pose-feedback controller as data collection, captures one image after every
atomic command, and constructs the next model input from the complete action
keyframe history.
"""

import argparse
import asyncio
import base64
import importlib.util
import inspect
import io
import json
import logging
import math
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import websockets
from PIL import Image

from evaluation.real_navila.realnav_transitions import build_rl_transitions, write_jsonl


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("navila_go2_client_dog")


def load_go2_capture_module():
    repo_root = Path(__file__).resolve().parents[3]
    default_candidates = [
        repo_root / "go2_keyboard_step_capture.py",
        repo_root / "unitree0714" / "runtime" / "go2_keyboard_step_capture.py",
    ]
    default_path = next((path for path in default_candidates if path.is_file()), default_candidates[0])
    module_path = Path(os.environ.get("GO2_CAPTURE_MODULE", str(default_path))).expanduser().resolve()
    if not module_path.is_file():
        raise FileNotFoundError(f"Go2 capture/control module not found: {module_path}")

    spec = importlib.util.spec_from_file_location("go2_keyboard_step_capture_runtime", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import Go2 capture/control module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    logger.info("Loaded Go2 capture/control module: %s", module_path)
    return module


_go2 = load_go2_capture_module()
ChannelFactoryInitialize = _go2.ChannelFactoryInitialize
ChannelSubscriber = _go2.ChannelSubscriber
LatestPose = _go2.LatestPose
SportClient = _go2.SportClient
SportModeState_ = _go2.SportModeState_
VideoClient = _go2.VideoClient
restore_motion_mode = _go2.restore_motion_mode
run_forward = _go2.run_forward
run_turn = _go2.run_turn
setup_motion_mode = _go2.setup_motion_mode
stop_robot = _go2.stop_robot
wait_for_pose = _go2.wait_for_pose


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def image_to_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def pose_to_dict(pose) -> Dict:
    return {
        "host_receive_time_ns": pose.host_receive_time_ns,
        "robot_sec": pose.robot_sec,
        "robot_nanosec": pose.robot_nanosec,
        "x_m": pose.x,
        "y_m": pose.y,
        "yaw_rad": pose.yaw,
        "yaw_deg": math.degrees(pose.yaw),
    }


class LatestAttitude:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: Optional[Tuple[float, float, float]] = None

    def update(self, msg: SportModeState_) -> None:
        sample = (
            float(msg.imu_state.rpy[0]),
            float(msg.imu_state.rpy[1]),
            float(msg.imu_state.rpy[2]),
        )
        with self._lock:
            self._sample = sample

    def get(self) -> Optional[Tuple[float, float, float]]:
        with self._lock:
            return self._sample


def wait_for_upright(
    latest_attitude: LatestAttitude,
    timeout: float,
    max_roll_pitch_rad: float,
) -> Tuple[bool, Optional[Tuple[float, float, float]]]:
    deadline = time.monotonic() + timeout
    last_sample = None
    while time.monotonic() < deadline:
        sample = latest_attitude.get()
        if sample is not None:
            last_sample = sample
            roll, pitch, _ = sample
            if abs(roll) <= max_roll_pitch_rad and abs(pitch) <= max_roll_pitch_rad:
                return True, sample
        time.sleep(0.05)
    return False, last_sample


def require_upright(
    latest_attitude: LatestAttitude,
    timeout: float,
    max_roll_pitch_deg: float,
) -> Tuple[float, float, float]:
    ok, attitude = wait_for_upright(
        latest_attitude,
        timeout,
        math.radians(max_roll_pitch_deg),
    )
    if ok and attitude is not None:
        roll, pitch, yaw = attitude
        logger.info(
            "Robot attitude ok: roll=%.1f deg pitch=%.1f deg yaw=%.1f deg",
            math.degrees(roll),
            math.degrees(pitch),
            math.degrees(yaw),
        )
        return attitude

    if attitude is None:
        raise RuntimeError("No Go2 attitude received; refusing to start rollout")

    roll, pitch, yaw = attitude
    raise RuntimeError(
        "Robot does not appear upright; refusing to start rollout. "
        f"roll={math.degrees(roll):.1f} deg, pitch={math.degrees(pitch):.1f} deg, "
        f"yaw={math.degrees(yaw):.1f} deg, limit={max_roll_pitch_deg:.1f} deg. "
        "Recover the robot to a stable standing posture before running the navigation client."
    )


def capture_image(video: VideoClient) -> Tuple[Image.Image, float]:
    started = time.monotonic()
    code, data = video.GetImageSample()
    latency_ms = (time.monotonic() - started) * 1000.0
    if code != 0 or not data:
        raise RuntimeError(f"camera request failed, code={code}")
    return Image.open(io.BytesIO(bytes(data))).convert("RGB"), latency_ms


def uniform_navila_history(keyframes: List[Image.Image], num_video_frames: int) -> Tuple[List[Image.Image], List[int]]:
    if not keyframes:
        raise ValueError("No keyframes available")
    if num_video_frames < 2:
        raise ValueError("num_video_frames must be at least 2")

    if len(keyframes) < num_video_frames:
        padding = num_video_frames - len(keyframes)
        black = Image.new("RGB", keyframes[-1].size, (0, 0, 0))
        return [black] * padding + list(keyframes), [-1] * padding + list(range(len(keyframes)))

    history_slots = num_video_frames - 1
    latest_index = len(keyframes) - 1
    sampled_indices = [int(slot * latest_index / history_slots) for slot in range(history_slots)]
    sampled_indices.append(latest_index)
    return [keyframes[index] for index in sampled_indices], sampled_indices


def ws_connect(server_url: str, **kwargs):
    # Avoid forwarding `proxy` through websockets 12's catch-all **kwargs to
    # asyncio.create_connection(), which rejects it only after awaiting.
    if "proxy" in inspect.signature(websockets.connect).parameters:
        kwargs["proxy"] = None
    return websockets.connect(server_url, **kwargs)


async def ws_infer(
    server_url: str,
    frames: List[Image.Image],
    instruction: str,
    timeout_s: float,
    meta: Dict,
) -> Dict:
    request = {
        "type": "inference_request",
        "timestamp": datetime.now().isoformat(),
        "instruction": instruction,
        "meta": meta,
    }
    for index, image in enumerate(frames):
        request[f"obs_{index}"] = image_to_b64(image)

    started = time.monotonic()
    try:
        async with ws_connect(
            server_url,
            ping_interval=None,
            max_size=None,
            open_timeout=timeout_s,
        ) as websocket:
            await websocket.send(json.dumps(request, ensure_ascii=False))
            response_raw = await asyncio.wait_for(websocket.recv(), timeout=timeout_s)
    except websockets.exceptions.ConnectionClosedError as exc:
        raise RuntimeError(
            "Inference server connection closed while waiting for a response. "
            "The remote inference process likely crashed during model.generate; check the server terminal for "
            "'Floating point exception', CUDA, or FlashAttention errors."
        ) from exc
    response = json.loads(response_raw)
    response["_client_latency_s"] = time.monotonic() - started
    return response


async def ws_ping(server_url: str, timeout_s: float) -> None:
    try:
        async with ws_connect(
            server_url,
            ping_interval=None,
            max_size=None,
            open_timeout=timeout_s,
        ) as websocket:
            await websocket.send(json.dumps({"type": "ping", "timestamp": datetime.now().isoformat()}))
            response_raw = await asyncio.wait_for(websocket.recv(), timeout=timeout_s)
    except TimeoutError as exc:
        raise RuntimeError(
            f"Inference server WebSocket preflight timed out after {timeout_s:.1f}s at {server_url}. "
            "TCP may be connected through the SSH tunnel, but the remote WebSocket service is not completing "
            "the opening handshake or ping response. Restart/check the remote inference service."
        ) from exc
    response = json.loads(response_raw)
    if response.get("type") != "pong":
        raise RuntimeError(f"Inference server ping failed: {response}")


def action_to_atomic_commands(parsed_action: Dict, atomic_forward_m: float, atomic_turn_deg: float) -> List[Tuple[str, float]]:
    action = parsed_action.get("action")
    if action == "move_forward":
        requested = max(0.0, float(parsed_action.get("meters", 0.0)))
        steps = max(1, min(3, int(round(requested / atomic_forward_m))))
        return [("forward", atomic_forward_m)] * steps
    if action in {"turn_left", "turn_right"}:
        requested = abs(float(parsed_action.get("degrees", atomic_turn_deg)))
        steps = max(1, min(3, int(round(requested / atomic_turn_deg))))
        signed_angle = math.radians(atomic_turn_deg if action == "turn_left" else -atomic_turn_deg)
        return [(action, signed_angle)] * steps
    if action == "stop":
        return []
    raise ValueError(f"Unsupported model action: {parsed_action}")


def require_requested_motion_mode(switcher, args) -> None:
    if args.keep_current_mode or args.allow_mode_mismatch:
        return

    requested_mode = args.mode.strip()
    if not requested_mode:
        return

    code, current = switcher.CheckMode()
    current_name = current.get("name") if code == 0 and current else None
    if current_name != requested_mode:
        raise RuntimeError(
            f"Requested motion mode {requested_mode!r}, but current mode is {current_name!r}. "
            "Refusing to disable joystick or send SportClient commands. "
            "Set MODE to the current safe mode, use KEEP_CURRENT_MODE=1, or pass --allow-mode-mismatch only after testing."
        )


def execute_atomic_command(command, sport, latest_pose, args):
    name, value = command
    if name == "forward":
        return run_forward(
            sport,
            latest_pose,
            value,
            args.forward_speed,
            args.distance_tolerance,
            args.control_period,
            args.max_forward_time,
            args.stuck_timeout,
            args.min_forward_progress,
            args.min_forward_speed,
            args.forward_slowdown_m,
            args.post_stop_settle,
        )

    return run_turn(
        sport,
        latest_pose,
        value,
        args.turn_speed,
        math.radians(args.yaw_tolerance_deg),
        args.control_period,
        args.max_turn_time,
        args.stuck_timeout,
        math.radians(args.min_turn_progress_deg),
        name,
        args.min_turn_speed,
        math.radians(args.turn_slowdown_deg),
        args.post_stop_settle,
    )


async def run(args):
    run_dir = ensure_dir(Path(args.run_dir).expanduser() / f"navila_go2_dog_{now_ts()}")
    episode_id = run_dir.name
    sent_dir = ensure_dir(run_dir / "sent")
    received_dir = ensure_dir(run_dir / "received")
    keyframe_dir = ensure_dir(run_dir / "keyframes")

    run_history: List[dict] = []
    keyframe_meta: List[dict] = []
    server_url = f"ws://{args.server_host}:{args.server_port}"
    switcher = None
    restore_mode = None
    sport = None
    joystick_disabled = False
    episode_outcome = "unknown"

    def ensure_motion_ready():
        nonlocal switcher, restore_mode, sport, joystick_disabled
        if sport is not None:
            return sport

        switcher, original_mode = setup_motion_mode(
            args.interface,
            "" if args.keep_current_mode else args.mode.strip(),
        )
        restore_mode = None if args.no_restore_mode else original_mode
        require_requested_motion_mode(switcher, args)

        sport = SportClient()
        sport.SetTimeout(10.0)
        sport.Init()
        sport.SwitchJoystick(False)
        joystick_disabled = True
        sport.BalanceStand()
        sport.SpeedLevel(1)
        return sport

    try:
        await ws_ping(server_url, args.server_preflight_timeout)
        logger.info("Inference server preflight ping ok: %s", server_url)

        ChannelFactoryInitialize(0, args.interface)
        latest_pose = LatestPose()
        latest_attitude = LatestAttitude()

        def update_sport_state(msg):
            latest_pose.update(msg)
            latest_attitude.update(msg)

        pose_subscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        pose_subscriber.Init(update_sport_state, 10)

        video = VideoClient()
        video.SetTimeout(3.0)
        video.Init()

        if not wait_for_pose(latest_pose, args.pose_timeout):
            raise RuntimeError(f"No Go2 pose received within {args.pose_timeout:.1f}s")
        if not args.skip_upright_check:
            require_upright(latest_attitude, args.upright_timeout, args.max_roll_pitch_deg)

        instruction = args.instruction.strip()
        if not instruction:
            instruction = input("请输入完整导航指令: ").strip()
        if not instruction:
            raise ValueError("导航指令不能为空")

        if not args.auto_start:
            input("请将Go2放到起点，按Enter采集初始图像并开始闭环推理...")
        time.sleep(args.settle)
        initial_image, initial_latency = capture_image(video)
        keyframes: List[Image.Image] = [initial_image]
        keyframe_meta.append(
            {
                "keyframe_index": 0,
                "source": "initial",
                "camera_latency_ms": round(initial_latency, 3),
                "time": datetime.now().isoformat(),
            }
        )
        initial_image.save(keyframe_dir / "keyframe_0000_initial.jpg", quality=95)

        for macro_step in range(args.max_steps):
            state_pose = latest_pose.get()
            model_frames, selected_indices = uniform_navila_history(keyframes, args.num_video_frames)
            request_dir = ensure_dir(sent_dir / f"step_{macro_step:04d}")
            for frame_index, image in enumerate(model_frames):
                image.save(request_dir / f"obs_{frame_index}.png")
            (request_dir / "history_indices.json").write_text(
                json.dumps(
                    {
                        "selected_keyframe_indices": selected_indices,
                        "current_keyframe_index": len(keyframes) - 1,
                        "num_total_keyframes": len(keyframes),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            request_meta = {
                "macro_step": macro_step,
                "selected_keyframe_indices": selected_indices,
                "current_keyframe_index": len(keyframes) - 1,
                "num_total_keyframes": len(keyframes),
                "num_video_frames": args.num_video_frames,
                "instruction": instruction,
            }
            (request_dir / "request_meta.json").write_text(
                json.dumps(request_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            response = await ws_infer(server_url, model_frames, instruction, args.timeout_s, request_meta)
            (received_dir / f"step_{macro_step:04d}.json").write_text(
                json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if response.get("type") != "inference_response" or response.get("status") != "success":
                raise RuntimeError(f"Inference server failed: {response}")

            parsed_action = response.get("parsed_action", {})
            predicted_text = response.get("predicted_text", "")
            record = {
                "episode_id": episode_id,
                "macro_step": macro_step,
                "policy_version": args.policy_version,
                "instruction": instruction,
                "selected_keyframe_indices": selected_indices,
                "request_meta": request_meta,
                "predicted_text": predicted_text,
                "parsed_action": parsed_action,
                "candidate_scores": response.get("candidate_scores") or [],
                "shadow_decision": response.get("shadow_decision"),
                "server_policy_mode": response.get("policy_mode", "generation"),
                "executed_policy": "navila_generation",
                "state_pose": None if state_pose is None else pose_to_dict(state_pose),
                "latency_s": response.get("_client_latency_s"),
                "server_latency_ms": response.get("latency_ms"),
                "primitive_results": [],
                "done": False,
                "terminal_reason": None,
            }
            logger.info(
                "macro=%d history=%s prediction=%s",
                macro_step,
                selected_indices,
                predicted_text,
            )

            if parsed_action.get("action") == "stop" or response.get("is_stop"):
                if sport is not None:
                    stop_robot(sport)
                record["stopped"] = True
                record["done"] = True
                record["terminal_reason"] = "model_stop"
                terminal_pose = latest_pose.get()
                record["next_pose"] = None if terminal_pose is None else pose_to_dict(terminal_pose)
                try:
                    time.sleep(args.settle)
                    terminal_image, terminal_latency = capture_image(video)
                    keyframe_index = len(keyframes)
                    keyframes.append(terminal_image)
                    terminal_image.save(
                        keyframe_dir / f"keyframe_{keyframe_index:04d}_macro_{macro_step:04d}_terminal.jpg",
                        quality=95,
                    )
                    record["terminal_keyframe_index"] = keyframe_index
                    record["terminal_camera_latency_ms"] = round(terminal_latency, 3)
                except Exception as exc:
                    record["terminal_capture_error"] = f"{type(exc).__name__}: {exc}"
                    logger.warning("terminal observation capture failed: %s", record["terminal_capture_error"])
                run_history.append(record)
                break

            if parsed_action.get("action") not in {"move_forward", "turn_left", "turn_right"}:
                logger.warning("unsupported model action, stopping rollout safely: %s", parsed_action)
                if sport is not None:
                    stop_robot(sport)
                record["unsupported_prediction"] = True
                record["done"] = True
                record["terminal_reason"] = "unsupported_prediction"
                run_history.append(record)
                break

            action_name = parsed_action.get("action")
            if action_name in {"turn_left", "turn_right"}:
                if run_history and run_history[-1].get("parsed_action", {}).get("action") == action_name:
                    same_turn_count = int(run_history[-1].get("same_turn_count", 1)) + 1
                else:
                    same_turn_count = 1
                record["same_turn_count"] = same_turn_count
                if args.max_same_turn > 0 and same_turn_count > args.max_same_turn:
                    logger.warning(
                        "same turn action repeated %d times (%s); stopping rollout safely. "
                        "This usually indicates fallback/action-prior collapse rather than useful navigation.",
                        same_turn_count,
                        action_name,
                    )
                    if sport is not None:
                        stop_robot(sport)
                    record["repeated_turn_guard"] = True
                    record["done"] = True
                    record["terminal_reason"] = "repeated_turn_guard"
                    run_history.append(record)
                    break
            else:
                record["same_turn_count"] = 0

            atomic_commands = action_to_atomic_commands(
                parsed_action,
                args.atomic_forward_m,
                args.atomic_turn_deg,
            )
            if args.confirm_each_step:
                answer = input(f"执行 {predicted_text!r}，共{len(atomic_commands)}个原子动作？[y/N] ").strip().lower()
                if answer != "y":
                    record["user_cancelled"] = True
                    record["done"] = True
                    record["terminal_reason"] = "human_cancelled_before_execution"
                    run_history.append(record)
                    break

            if not args.skip_upright_check:
                require_upright(latest_attitude, args.upright_timeout, args.max_roll_pitch_deg)
            motion_sport = ensure_motion_ready()
            all_ok = True
            for primitive_index, command in enumerate(atomic_commands):
                result = execute_atomic_command(command, motion_sport, latest_pose, args)
                time.sleep(args.settle)
                image, camera_latency = capture_image(video)
                keyframe_index = len(keyframes)
                keyframes.append(image)
                image.save(
                    keyframe_dir / f"keyframe_{keyframe_index:04d}_macro_{macro_step:04d}_primitive_{primitive_index:02d}.jpg",
                    quality=95,
                )
                primitive_record = {
                    "primitive_index": primitive_index,
                    "command": result.command,
                    "target": result.target,
                    "start_pose": pose_to_dict(result.start_pose),
                    "end_pose": pose_to_dict(result.end_pose),
                    "measured_forward_m": result.measured_forward_m,
                    "measured_yaw_rad": result.measured_yaw_rad,
                    "measured_yaw_deg": math.degrees(result.measured_yaw_rad),
                    "timed_out": result.timed_out,
                    "keyframe_index": keyframe_index,
                    "camera_latency_ms": round(camera_latency, 3),
                }
                keyframe_meta.append(
                    {
                        **primitive_record,
                        "source": "atomic_action_end",
                        "macro_step": macro_step,
                        "time": datetime.now().isoformat(),
                    }
                )
                record["primitive_results"].append(primitive_record)
                if result.timed_out:
                    all_ok = False
                    logger.warning("atomic action timed out; aborting rollout")
                    break

            record["execute_ok"] = all_ok
            record["num_keyframes_after_action"] = len(keyframes)
            end_pose = latest_pose.get()
            record["next_pose"] = None if end_pose is None else pose_to_dict(end_pose)
            if not all_ok:
                record["done"] = True
                record["terminal_reason"] = "motion_timeout"
            run_history.append(record)
            if not all_ok:
                break
        else:
            if run_history:
                run_history[-1]["done"] = True
                run_history[-1]["terminal_reason"] = "max_steps"

        if args.label_episode_outcome and run_history:
            answer = input("本回合是否真正到达导航/抓取交接位？[y=成功/n=失败/u=未知] ").strip().lower()
            if answer == "y":
                episode_outcome = "success"
            elif answer == "n":
                episode_outcome = "failure"

    finally:
        if sport is not None:
            try:
                stop_robot(sport)
            except Exception as exc:
                logger.warning("failed to stop robot during cleanup: %s: %s", type(exc).__name__, exc)
            if joystick_disabled:
                try:
                    sport.SwitchJoystick(True)
                except Exception as exc:
                    logger.warning("failed to restore joystick during cleanup: %s: %s", type(exc).__name__, exc)
        if switcher is not None:
            restore_motion_mode(switcher, restore_mode)
        (run_dir / "run_history.json").write_text(
            json.dumps(run_history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (run_dir / "keyframe_history.json").write_text(
            json.dumps(keyframe_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        transitions = build_rl_transitions(run_history, episode_id, episode_outcome)
        write_jsonl(run_dir / "rl_transitions.jsonl", transitions)
        episode_summary = {
            "schema_version": "realnav_online_episode_v1",
            "episode_id": episode_id,
            "policy_version": args.policy_version,
            "episode_outcome": episode_outcome,
            "num_records": len(run_history),
            "num_transitions": len(transitions),
            "num_rl_eligible": sum(bool(row.get("rl_eligible")) for row in transitions),
            "critic_controls_robot": False,
            "note": "Shadow critic decisions are logged only; executed actions come from NaVILA generation.",
        }
        (run_dir / "episode_summary.json").write_text(
            json.dumps(episode_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Go2 rollout saved to %s", run_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("NaVILA Go2 dog closed-loop inference client")
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--mode", default="normal")
    parser.add_argument("--keep-current-mode", action="store_true")
    parser.add_argument("--no-restore-mode", action="store_true")
    parser.add_argument("--server-host", required=True)
    parser.add_argument("--server-port", type=int, default=8001)
    parser.add_argument("--server-preflight-timeout", type=float, default=30.0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--instruction", default="")
    parser.add_argument("--policy-version", default="checkpoint-300")
    parser.add_argument(
        "--label-episode-outcome",
        action="store_true",
        help="Ask for success/failure after the rollout. Unknown outcomes are never RL-eligible.",
    )
    parser.add_argument("--num-video-frames", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--confirm-each-step", action="store_true")
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--allow-mode-mismatch", action="store_true")
    parser.add_argument("--skip-upright-check", action="store_true")
    parser.add_argument("--upright-timeout", type=float, default=3.0)
    parser.add_argument("--max-roll-pitch-deg", type=float, default=25.0)
    parser.add_argument(
        "--max-same-turn",
        type=int,
        default=4,
        help="Stop safely if the same left/right turn macro action repeats more than this many times. Use 0 to disable.",
    )

    parser.add_argument("--atomic-forward-m", type=float, default=0.25)
    parser.add_argument("--atomic-turn-deg", type=float, default=15.0)
    parser.add_argument("--forward-speed", type=float, default=0.25)
    parser.add_argument("--turn-speed", type=float, default=0.45)
    parser.add_argument("--min-forward-speed", type=float, default=0.08)
    parser.add_argument("--forward-slowdown-m", type=float, default=0.12)
    parser.add_argument("--min-turn-speed", type=float, default=0.12)
    parser.add_argument("--turn-slowdown-deg", type=float, default=10.0)
    parser.add_argument("--post-stop-settle", type=float, default=0.12)
    parser.add_argument("--distance-tolerance", type=float, default=0.015)
    parser.add_argument("--yaw-tolerance-deg", type=float, default=1.5)
    parser.add_argument("--control-period", type=float, default=0.05)
    parser.add_argument("--settle", type=float, default=0.2)
    parser.add_argument("--pose-timeout", type=float, default=10.0)
    parser.add_argument("--max-forward-time", type=float, default=2.5)
    parser.add_argument("--max-turn-time", type=float, default=2.0)
    parser.add_argument("--stuck-timeout", type=float, default=1.0)
    parser.add_argument("--min-forward-progress", type=float, default=0.015)
    parser.add_argument("--min-turn-progress-deg", type=float, default=2.0)
    parser.add_argument("--run-dir", default="./runs_navila_go2_dog")
    return parser.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
