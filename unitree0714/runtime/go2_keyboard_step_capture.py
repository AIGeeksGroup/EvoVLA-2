#!/usr/bin/env python3
"""Keyboard step control for Go2 with image and pose capture after each step."""

import argparse
import csv
import json
import math
import os
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple


SDK_PATH = os.environ.get("UNITREE_SDK_ROOT")
if SDK_PATH and SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_


def default_output_dir() -> Path:
    base_dir = (Path.home() / "captures" / "step_capture")
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    existing_dirs = []
    if base_dir.is_dir():
        existing_dirs = [path for path in base_dir.iterdir() if path.is_dir()]

    max_prefixed_index = 0
    for path in existing_dirs:
        prefix = path.name.split("_", 1)[0]
        if len(prefix) == 4 and prefix.isdigit():
            max_prefixed_index = max(max_prefixed_index, int(prefix))

    next_index = max_prefixed_index + 1
    while True:
        output_dir = base_dir / f"{next_index:04d}_{session_time}"
        if not output_dir.exists():
            return output_dir
        next_index += 1


@dataclass(frozen=True)
class PoseSample:
    host_receive_time_ns: int
    robot_sec: int
    robot_nanosec: int
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class CommandResult:
    command: str
    target: float
    started_ns: int
    ended_ns: int
    start_pose: PoseSample
    end_pose: PoseSample
    measured_forward_m: float
    measured_yaw_rad: float
    timed_out: bool


class LatestPose:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: Optional[PoseSample] = None

    def update(self, msg: SportModeState_) -> None:
        sample = PoseSample(
            host_receive_time_ns=time.time_ns(),
            robot_sec=int(msg.stamp.sec),
            robot_nanosec=int(msg.stamp.nanosec),
            x=float(msg.position[0]),
            y=float(msg.position[1]),
            yaw=float(msg.imu_state.rpy[2]),
        )
        with self._lock:
            self._sample = sample

    def get(self) -> Optional[PoseSample]:
        with self._lock:
            return self._sample


class RawTerminal:
    def __enter__(self) -> "RawTerminal":
        self._fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def read_key(self) -> str:
        return sys.stdin.read(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Go2 keyboard step control; capture front image and x/y/yaw after every command."
    )
    parser.add_argument("--interface", default="eth0", help="network interface connected to Go2")
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output_dir(),
        help="Output session directory",
    )
    parser.add_argument(
        "--instruction",
        default="",
        help="Complete episode instruction; saved as instruction.txt for NaVILA training.",
    )
    parser.add_argument(
        "--mode",
        default="normal",
        help="Motion mode to select first; default normal. Use --keep-current-mode to skip switching.",
    )
    parser.add_argument(
        "--keep-current-mode",
        action="store_true",
        help="Do not select a motion mode before starting.",
    )
    parser.add_argument(
        "--no-restore-mode",
        action="store_true",
        help="Do not restore the motion mode that was active before this script started.",
    )
    parser.add_argument("--forward-distance", type=float, default=0.25, help="Forward step distance in meters")
    parser.add_argument("--turn-deg", type=float, default=15.0, help="Turn step angle in degrees")
    parser.add_argument("--forward-speed", type=float, default=0.25, help="Forward speed in m/s")
    parser.add_argument("--turn-speed", type=float, default=0.45, help="Turn speed in rad/s")
    parser.add_argument("--min-forward-speed", type=float, default=0.08, help="Minimum body speed near target")
    parser.add_argument("--forward-slowdown-m", type=float, default=0.12, help="Start forward deceleration at this remaining distance")
    parser.add_argument("--min-turn-speed", type=float, default=0.12, help="Minimum yaw speed near target")
    parser.add_argument("--turn-slowdown-deg", type=float, default=10.0, help="Start yaw deceleration at this remaining angle")
    parser.add_argument("--post-stop-settle", type=float, default=0.12, help="Wait before measuring final pose after StopMove")
    parser.add_argument("--distance-tolerance", type=float, default=0.015, help="Forward stop tolerance in meters")
    parser.add_argument("--yaw-tolerance-deg", type=float, default=0.5, help="Turn stop tolerance in degrees")
    parser.add_argument("--control-period", type=float, default=0.05, help="Move command resend period in seconds")
    parser.add_argument("--settle", type=float, default=0.2, help="Seconds to wait before capture after stopping")
    parser.add_argument("--pose-timeout", type=float, default=10.0, help="Seconds to wait for initial pose")
    parser.add_argument("--max-forward-time", type=float, default=2.5, help="Forward command timeout in seconds")
    parser.add_argument("--max-turn-time", type=float, default=2.0, help="Turn command timeout in seconds")
    parser.add_argument(
        "--stuck-timeout",
        type=float,
        default=1.0,
        help="Stop early if pose barely changes for this many seconds.",
    )
    parser.add_argument(
        "--min-forward-progress",
        type=float,
        default=0.015,
        help="Minimum forward progress before stuck-timeout expires.",
    )
    parser.add_argument(
        "--min-turn-progress-deg",
        type=float,
        default=2.0,
        help="Minimum yaw progress before stuck-timeout expires.",
    )
    return parser.parse_args()


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def wait_for_pose(latest_pose: LatestPose, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if latest_pose.get() is not None:
            return True
        time.sleep(0.05)
    return False


def forward_progress(start: PoseSample, current: PoseSample) -> float:
    dx = current.x - start.x
    dy = current.y - start.y
    return dx * math.cos(start.yaw) + dy * math.sin(start.yaw)


def run_forward(
    sport: SportClient,
    latest_pose: LatestPose,
    distance: float,
    speed: float,
    tolerance: float,
    period: float,
    timeout: float,
    stuck_timeout: float,
    min_progress: float,
    min_speed: float = 0.08,
    slowdown_distance: float = 0.12,
    post_stop_settle: float = 0.12,
) -> CommandResult:
    start_pose = require_pose(latest_pose)
    started_ns = time.time_ns()
    timed_out = False
    deadline = time.monotonic() + timeout
    stuck_deadline = time.monotonic() + stuck_timeout
    max_progress = 0.0

    while time.monotonic() < deadline:
        pose = latest_pose.get()
        if pose is not None:
            progress = forward_progress(start_pose, pose)
            max_progress = max(max_progress, progress)
            if progress >= max(0.0, distance - tolerance):
                break
            if time.monotonic() >= stuck_deadline and max_progress < min_progress:
                timed_out = True
                break
        remaining = max(0.0, distance - max(0.0, progress if pose is not None else max_progress))
        if slowdown_distance > 0.0 and remaining < slowdown_distance:
            commanded_speed = speed * remaining / slowdown_distance
            commanded_speed = max(min_speed, commanded_speed)
        else:
            commanded_speed = speed
        sport.Move(min(speed, commanded_speed), 0.0, 0.0)
        time.sleep(period)
    else:
        timed_out = True

    stop_robot(sport)
    time.sleep(max(0.0, post_stop_settle))
    end_pose = require_pose(latest_pose)
    return CommandResult(
        command="forward",
        target=distance,
        started_ns=started_ns,
        ended_ns=time.time_ns(),
        start_pose=start_pose,
        end_pose=end_pose,
        measured_forward_m=forward_progress(start_pose, end_pose),
        measured_yaw_rad=wrap_angle(end_pose.yaw - start_pose.yaw),
        timed_out=timed_out,
    )


def run_turn(
    sport: SportClient,
    latest_pose: LatestPose,
    target_rad: float,
    speed: float,
    tolerance_rad: float,
    period: float,
    timeout: float,
    stuck_timeout: float,
    min_progress_rad: float,
    name: str,
    min_speed: float = 0.12,
    slowdown_angle_rad: float = math.radians(10.0),
    post_stop_settle: float = 0.12,
) -> CommandResult:
    start_pose = require_pose(latest_pose)
    direction = 1.0 if target_rad >= 0.0 else -1.0
    abs_target = abs(target_rad)
    started_ns = time.time_ns()
    timed_out = False
    deadline = time.monotonic() + timeout
    stuck_deadline = time.monotonic() + stuck_timeout
    max_progress = 0.0

    while time.monotonic() < deadline:
        pose = latest_pose.get()
        if pose is not None:
            turned = abs(wrap_angle(pose.yaw - start_pose.yaw))
            max_progress = max(max_progress, turned)
            if turned >= max(0.0, abs_target - tolerance_rad):
                break
            if time.monotonic() >= stuck_deadline and max_progress < min_progress_rad:
                timed_out = True
                break
        remaining = max(0.0, abs_target - (turned if pose is not None else max_progress))
        if slowdown_angle_rad > 0.0 and remaining < slowdown_angle_rad:
            commanded_speed = speed * remaining / slowdown_angle_rad
            commanded_speed = max(min_speed, commanded_speed)
        else:
            commanded_speed = speed
        sport.Move(0.0, 0.0, direction * min(speed, commanded_speed))
        time.sleep(period)
    else:
        timed_out = True

    stop_robot(sport)
    time.sleep(max(0.0, post_stop_settle))
    end_pose = require_pose(latest_pose)
    return CommandResult(
        command=name,
        target=target_rad,
        started_ns=started_ns,
        ended_ns=time.time_ns(),
        start_pose=start_pose,
        end_pose=end_pose,
        measured_forward_m=forward_progress(start_pose, end_pose),
        measured_yaw_rad=wrap_angle(end_pose.yaw - start_pose.yaw),
        timed_out=timed_out,
    )


def run_stop(sport: SportClient, latest_pose: LatestPose) -> CommandResult:
    start_pose = require_pose(latest_pose)
    started_ns = time.time_ns()
    stop_robot(sport)
    end_pose = require_pose(latest_pose)
    return CommandResult(
        command="stop",
        target=0.0,
        started_ns=started_ns,
        ended_ns=time.time_ns(),
        start_pose=start_pose,
        end_pose=end_pose,
        measured_forward_m=forward_progress(start_pose, end_pose),
        measured_yaw_rad=wrap_angle(end_pose.yaw - start_pose.yaw),
        timed_out=False,
    )


def stop_robot(sport: SportClient) -> None:
    sport.StopMove()
    time.sleep(0.05)
    sport.Move(0.0, 0.0, 0.0)


def require_pose(latest_pose: LatestPose) -> PoseSample:
    pose = latest_pose.get()
    if pose is None:
        raise RuntimeError("pose is unavailable")
    return pose


def capture_named_image(
    video: VideoClient,
    image_dir: Path,
    image_index: int,
) -> Tuple[str, int, int, float]:
    request_ns = time.time_ns()
    start_mono = time.monotonic()
    code, data = video.GetImageSample()
    receive_ns = time.time_ns()
    latency_ms = (time.monotonic() - start_mono) * 1000.0
    if code != 0 or not data:
        raise RuntimeError(f"camera request failed, code={code}")

    image_name = f"{image_index:04d}.jpg"
    image_path = image_dir / image_name
    image_path.write_bytes(bytes(data))
    return f"images/{image_name}", request_ns, receive_ns, latency_ms


def capture_image(video: VideoClient, image_dir: Path, command_index: int) -> Tuple[str, int, int, float]:
    return capture_named_image(video, image_dir, command_index + 2)


def write_row(
    writer: csv.DictWriter,
    index: int,
    key: str,
    result: CommandResult,
    image_file: str,
    image_request_ns: int,
    image_receive_ns: int,
    image_latency_ms: float,
) -> None:
    writer.writerow(
        {
            "command_id": index,
            "key": "space" if key == " " else key,
            "command": result.command,
            "target": f"{result.target:.9f}",
            "timed_out": int(result.timed_out),
            "command_started_ns": result.started_ns,
            "command_ended_ns": result.ended_ns,
            "start_pose_host_receive_time_ns": result.start_pose.host_receive_time_ns,
            "start_pose_robot_sec": result.start_pose.robot_sec,
            "start_pose_robot_nanosec": result.start_pose.robot_nanosec,
            "start_x_m": f"{result.start_pose.x:.9f}",
            "start_y_m": f"{result.start_pose.y:.9f}",
            "start_yaw_rad": f"{result.start_pose.yaw:.9f}",
            "end_pose_host_receive_time_ns": result.end_pose.host_receive_time_ns,
            "end_pose_robot_sec": result.end_pose.robot_sec,
            "end_pose_robot_nanosec": result.end_pose.robot_nanosec,
            "end_x_m": f"{result.end_pose.x:.9f}",
            "end_y_m": f"{result.end_pose.y:.9f}",
            "end_yaw_rad": f"{result.end_pose.yaw:.9f}",
            "measured_forward_m": f"{result.measured_forward_m:.9f}",
            "measured_yaw_rad": f"{result.measured_yaw_rad:.9f}",
            "measured_yaw_deg": f"{math.degrees(result.measured_yaw_rad):.6f}",
            "image_file": image_file,
            "image_request_start_ns": image_request_ns,
            "image_receive_time_ns": image_receive_ns,
            "image_rpc_latency_ms": f"{image_latency_ms:.3f}",
        }
    )


def setup_motion_mode(interface: str, mode: str) -> Tuple[MotionSwitcherClient, Optional[str]]:
    switcher = MotionSwitcherClient()
    switcher.SetTimeout(5.0)
    switcher.Init()
    original_mode = None
    try:
        current = switcher.CheckMode()
        print(f"Motion mode before: {current}", flush=True)
        if current[0] == 0 and current[1]:
            original_mode = current[1].get("name")
        if mode:
            print(f"Selecting motion mode {mode!r}: {switcher.SelectMode(mode)}", flush=True)
            time.sleep(0.8)
            print(f"Motion mode after: {switcher.CheckMode()}", flush=True)
    except Exception as exc:
        print(f"warning: motion mode check/select failed on {interface}: {type(exc).__name__}: {exc}", flush=True)
    return switcher, original_mode


def restore_motion_mode(switcher: MotionSwitcherClient, original_mode: Optional[str]) -> None:
    if not original_mode:
        return
    try:
        current = switcher.CheckMode()
        current_name = current[1].get("name") if current[0] == 0 and current[1] else None
        if current_name == original_mode:
            print(f"Motion mode already restored: {original_mode}", flush=True)
            return
        print(f"Restoring motion mode {original_mode!r}: {switcher.SelectMode(original_mode)}", flush=True)
        time.sleep(0.8)
        print(f"Motion mode final: {switcher.CheckMode()}", flush=True)
    except Exception as exc:
        print(f"warning: restore motion mode failed: {type(exc).__name__}: {exc}", flush=True)


def run() -> int:
    args = parse_args()
    turn_rad = math.radians(args.turn_deg)
    yaw_tolerance_rad = math.radians(args.yaw_tolerance_deg)
    min_turn_progress_rad = math.radians(args.min_turn_progress_deg)

    if args.forward_distance <= 0 or args.forward_speed <= 0 or args.turn_speed <= 0:
        print("error: distances and speeds must be positive", file=sys.stderr)
        return 2

    output_dir = args.output.expanduser().resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=False)
    csv_path = output_dir / "commands.csv"

    ChannelFactoryInitialize(0, args.interface)
    switcher, original_mode = setup_motion_mode(args.interface, "" if args.keep_current_mode else args.mode.strip())
    restore_mode = None if args.no_restore_mode else original_mode

    latest_pose = LatestPose()
    pose_subscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    pose_subscriber.Init(latest_pose.update, 10)

    sport = SportClient()
    sport.SetTimeout(10.0)
    sport.Init()
    sport.SwitchJoystick(False)
    sport.BalanceStand()
    sport.SpeedLevel(1)

    video = VideoClient()
    video.SetTimeout(3.0)
    video.Init()

    print(f"Waiting for rt/sportmodestate on {args.interface}...", flush=True)
    if not wait_for_pose(latest_pose, args.pose_timeout):
        print(f"error: no pose received within {args.pose_timeout:.1f} s", file=sys.stderr)
        restore_motion_mode(switcher, restore_mode)
        return 1

    instruction = args.instruction.strip()
    if instruction:
        (output_dir / "instruction.txt").write_text(instruction + "\n", encoding="utf-8")
    else:
        print(
            "warning: --instruction is empty; add instruction.txt before building the NaVILA dataset",
            flush=True,
        )

    # Capture the observation before command 0.  Every commands.csv image is
    # post-action, so this separate frame is required to supervise the first
    # action without shifting labels by one step.
    time.sleep(args.settle)
    initial_image, initial_request_ns, initial_receive_ns, initial_latency_ms = capture_named_image(
        video, image_dir, 1
    )
    initial_pose = require_pose(latest_pose)
    (output_dir / "initial_observation.json").write_text(
        json.dumps(
            {
                "image_file": initial_image,
                "image_request_start_ns": initial_request_ns,
                "image_receive_time_ns": initial_receive_ns,
                "image_rpc_latency_ms": round(initial_latency_ms, 3),
                "pose_host_receive_time_ns": initial_pose.host_receive_time_ns,
                "pose_robot_sec": initial_pose.robot_sec,
                "pose_robot_nanosec": initial_pose.robot_nanosec,
                "x_m": initial_pose.x,
                "y_m": initial_pose.y,
                "yaw_rad": initial_pose.yaw,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Initial observation: {initial_image}", flush=True)

    fieldnames = [
        "command_id",
        "key",
        "command",
        "target",
        "timed_out",
        "command_started_ns",
        "command_ended_ns",
        "start_pose_host_receive_time_ns",
        "start_pose_robot_sec",
        "start_pose_robot_nanosec",
        "start_x_m",
        "start_y_m",
        "start_yaw_rad",
        "end_pose_host_receive_time_ns",
        "end_pose_robot_sec",
        "end_pose_robot_nanosec",
        "end_x_m",
        "end_y_m",
        "end_yaw_rad",
        "measured_forward_m",
        "measured_yaw_rad",
        "measured_yaw_deg",
        "image_file",
        "image_request_start_ns",
        "image_receive_time_ns",
        "image_rpc_latency_ms",
    ]

    print("Keys: w=forward 25cm, a=left 15deg, d=right 15deg, space/s=stop, q=quit", flush=True)
    print(
        f"Config: mode={'keep-current' if args.keep_current_mode else args.mode}, "
        f"vx={args.forward_speed:g} m/s, wz={args.turn_speed:g} rad/s, "
        f"vx-min={args.min_forward_speed:g}, wz-min={args.min_turn_speed:g}, "
        f"stuck-timeout={args.stuck_timeout:g}s",
        flush=True,
    )
    print(f"Data will be saved to {output_dir}", flush=True)

    command_index = 0
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file, RawTerminal():
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            csv_file.flush()

            while True:
                key = sys.stdin.read(1)
                if key in ("q", "\x03"):
                    break
                if key not in ("w", "a", "d", " ", "s"):
                    continue

                try:
                    if key == "w":
                        result = run_forward(
                            sport,
                            latest_pose,
                            args.forward_distance,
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
                    elif key == "a":
                        result = run_turn(
                            sport,
                            latest_pose,
                            turn_rad,
                            args.turn_speed,
                            yaw_tolerance_rad,
                            args.control_period,
                            args.max_turn_time,
                            args.stuck_timeout,
                            min_turn_progress_rad,
                            "turn_left",
                            args.min_turn_speed,
                            math.radians(args.turn_slowdown_deg),
                            args.post_stop_settle,
                        )
                    elif key == "d":
                        result = run_turn(
                            sport,
                            latest_pose,
                            -turn_rad,
                            args.turn_speed,
                            yaw_tolerance_rad,
                            args.control_period,
                            args.max_turn_time,
                            args.stuck_timeout,
                            min_turn_progress_rad,
                            "turn_right",
                            args.min_turn_speed,
                            math.radians(args.turn_slowdown_deg),
                            args.post_stop_settle,
                        )
                    else:
                        result = run_stop(sport, latest_pose)

                    time.sleep(args.settle)
                    image_file, image_request_ns, image_receive_ns, image_latency_ms = capture_image(
                        video, image_dir, command_index
                    )
                    result = CommandResult(
                        command=result.command,
                        target=result.target,
                        started_ns=result.started_ns,
                        ended_ns=result.ended_ns,
                        start_pose=result.start_pose,
                        end_pose=require_pose(latest_pose),
                        measured_forward_m=forward_progress(result.start_pose, require_pose(latest_pose)),
                        measured_yaw_rad=wrap_angle(require_pose(latest_pose).yaw - result.start_pose.yaw),
                        timed_out=result.timed_out,
                    )
                    write_row(
                        writer,
                        command_index,
                        key,
                        result,
                        image_file,
                        image_request_ns,
                        image_receive_ns,
                        image_latency_ms,
                    )
                    csv_file.flush()
                    print(
                        f"\r#{command_index} {result.command}: "
                        f"forward={result.measured_forward_m:.3f}m "
                        f"yaw={math.degrees(result.measured_yaw_rad):.1f}deg "
                        f"timeout={result.timed_out} image={image_file}\n",
                        flush=True,
                    )
                    command_index += 1
                except Exception as exc:
                    stop_robot(sport)
                    print(f"\rerror while handling key {key!r}: {type(exc).__name__}: {exc}\n", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop_robot(sport)
        try:
            sport.SwitchJoystick(True)
        except Exception:
            pass
        restore_motion_mode(switcher, restore_mode)
        print(f"Stopped. Data: {output_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
