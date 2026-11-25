#!/usr/bin/env python3
"""Keyboard step control for Go2 without data capture."""

import argparse
import math
import os
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass
from typing import Optional, Tuple


SDK_PATH = os.environ.get("UNITREE_SDK_ROOT")
if SDK_PATH and SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_


@dataclass(frozen=True)
class PoseSample:
    x: float
    y: float
    yaw: float


class LatestPose:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: Optional[PoseSample] = None

    def update(self, msg: SportModeState_) -> None:
        sample = PoseSample(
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Go2 keyboard step control without image/data capture.")
    parser.add_argument("--interface", default="eth0", help="Network interface connected to Go2")
    parser.add_argument(
        "--mode",
        default="normal",
        help="Motion mode to select first; use --keep-current-mode to skip switching",
    )
    parser.add_argument(
        "--keep-current-mode",
        action="store_true",
        help="Do not select a motion mode before starting",
    )
    parser.add_argument(
        "--no-restore-mode",
        action="store_true",
        help="Do not restore the motion mode that was active before this script started",
    )
    parser.add_argument("--forward-distance", type=float, default=0.25, help="Forward step distance in meters")
    parser.add_argument("--backward-distance", type=float, default=0.1, help="Backward step distance in meters")
    parser.add_argument("--turn-deg", type=float, default=30.0, help="Turn step angle in degrees")
    parser.add_argument("--forward-speed", type=float, default=0.25, help="Forward speed in m/s")
    parser.add_argument("--backward-speed", type=float, default=0.20, help="Backward speed in m/s")
    parser.add_argument("--turn-speed", type=float, default=0.45, help="Turn speed in rad/s")
    parser.add_argument("--distance-tolerance", type=float, default=0.015, help="Forward stop tolerance in meters")
    parser.add_argument("--yaw-tolerance-deg", type=float, default=0.8, help="Turn stop tolerance in degrees")
    parser.add_argument("--control-period", type=float, default=0.05, help="Move command resend period in seconds")
    parser.add_argument("--pose-timeout", type=float, default=10.0, help="Seconds to wait for initial pose")
    parser.add_argument("--max-forward-time", type=float, default=2.5, help="Forward command timeout in seconds")
    parser.add_argument("--max-turn-time", type=float, default=3.0, help="Turn command timeout in seconds")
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


def require_pose(latest_pose: LatestPose) -> PoseSample:
    pose = latest_pose.get()
    if pose is None:
        raise RuntimeError("pose is unavailable")
    return pose


def forward_progress(start: PoseSample, current: PoseSample) -> float:
    dx = current.x - start.x
    dy = current.y - start.y
    return dx * math.cos(start.yaw) + dy * math.sin(start.yaw)


def stop_robot(sport: SportClient) -> None:
    sport.StopMove()
    time.sleep(0.05)
    sport.Move(0.0, 0.0, 0.0)


def run_forward(
    sport: SportClient,
    latest_pose: LatestPose,
    distance: float,
    speed: float,
    tolerance: float,
    period: float,
    timeout: float,
) -> Tuple[float, bool]:
    start_pose = require_pose(latest_pose)
    deadline = time.monotonic() + timeout
    timed_out = False

    while time.monotonic() < deadline:
        pose = latest_pose.get()
        if pose is not None and forward_progress(start_pose, pose) >= max(0.0, distance - tolerance):
            break
        sport.Move(speed, 0.0, 0.0)
        time.sleep(period)
    else:
        timed_out = True

    stop_robot(sport)
    end_pose = require_pose(latest_pose)
    return forward_progress(start_pose, end_pose), timed_out


def run_backward(
    sport: SportClient,
    latest_pose: LatestPose,
    distance: float,
    speed: float,
    tolerance: float,
    period: float,
    timeout: float,
) -> Tuple[float, bool]:
    start_pose = require_pose(latest_pose)
    deadline = time.monotonic() + timeout
    timed_out = False

    while time.monotonic() < deadline:
        pose = latest_pose.get()
        if pose is not None and forward_progress(start_pose, pose) <= -max(0.0, distance - tolerance):
            break
        sport.Move(-speed, 0.0, 0.0)
        time.sleep(period)
    else:
        timed_out = True

    stop_robot(sport)
    end_pose = require_pose(latest_pose)
    return forward_progress(start_pose, end_pose), timed_out


def run_turn(
    sport: SportClient,
    latest_pose: LatestPose,
    target_rad: float,
    speed: float,
    tolerance_rad: float,
    period: float,
    timeout: float,
) -> Tuple[float, bool]:
    start_pose = require_pose(latest_pose)
    direction = 1.0 if target_rad >= 0.0 else -1.0
    abs_target = abs(target_rad)
    deadline = time.monotonic() + timeout
    timed_out = False

    while time.monotonic() < deadline:
        pose = latest_pose.get()
        if pose is not None:
            turned = abs(wrap_angle(pose.yaw - start_pose.yaw))
            if turned >= max(0.0, abs_target - tolerance_rad):
                break
        sport.Move(0.0, 0.0, direction * speed)
        time.sleep(period)
    else:
        timed_out = True

    stop_robot(sport)
    end_pose = require_pose(latest_pose)
    return wrap_angle(end_pose.yaw - start_pose.yaw), timed_out


def setup_motion_mode(mode: str) -> Tuple[MotionSwitcherClient, Optional[str]]:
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
        print(f"warning: motion mode check/select failed: {type(exc).__name__}: {exc}", flush=True)
    return switcher, original_mode


def restore_motion_mode(switcher: MotionSwitcherClient, original_mode: Optional[str]) -> None:
    if not original_mode:
        return
    try:
        current = switcher.CheckMode()
        current_name = current[1].get("name") if current[0] == 0 and current[1] else None
        if current_name != original_mode:
            print(f"Restoring motion mode {original_mode!r}: {switcher.SelectMode(original_mode)}", flush=True)
    except Exception as exc:
        print(f"warning: restore motion mode failed: {type(exc).__name__}: {exc}", flush=True)


def run() -> int:
    args = parse_args()
    if (
        args.forward_distance <= 0
        or args.backward_distance <= 0
        or args.forward_speed <= 0
        or args.backward_speed <= 0
        or args.turn_speed <= 0
    ):
        print("error: distances and speeds must be positive", file=sys.stderr)
        return 2

    ChannelFactoryInitialize(0, args.interface)
    switcher, original_mode = setup_motion_mode("" if args.keep_current_mode else args.mode.strip())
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

    print(f"Waiting for rt/sportmodestate on {args.interface}...", flush=True)
    if not wait_for_pose(latest_pose, args.pose_timeout):
        print(
            f"error: no pose received within {args.pose_timeout:.1f} s; check --interface",
            file=sys.stderr,
        )
        restore_motion_mode(switcher, restore_mode)
        return 1

    turn_rad = math.radians(args.turn_deg)
    yaw_tolerance_rad = math.radians(args.yaw_tolerance_deg)

    print("Keys: w=forward, x=backward, a=left, d=right, space/s=stop, q=quit", flush=True)
    print(
        f"Config: interface={args.interface}, forward={args.forward_distance:g} m, "
        f"backward={args.backward_distance:g} m, turn={args.turn_deg:g} deg, "
        f"vx={args.forward_speed:g} m/s, back_vx={args.backward_speed:g} m/s, "
        f"wz={args.turn_speed:g} rad/s",
        flush=True,
    )

    try:
        with RawTerminal():
            while True:
                key = sys.stdin.read(1)
                if key in ("q", "\x03"):
                    break
                if key not in ("w", "x", "a", "d", " ", "s"):
                    continue

                try:
                    if key == "w":
                        moved, timed_out = run_forward(
                            sport,
                            latest_pose,
                            args.forward_distance,
                            args.forward_speed,
                            args.distance_tolerance,
                            args.control_period,
                            args.max_forward_time,
                        )
                        print(f"\rforward: {moved:.3f} m timeout={timed_out}\n", flush=True)
                    elif key == "x":
                        moved, timed_out = run_backward(
                            sport,
                            latest_pose,
                            args.backward_distance,
                            args.backward_speed,
                            args.distance_tolerance,
                            args.control_period,
                            args.max_forward_time,
                        )
                        print(f"\rbackward: {moved:.3f} m timeout={timed_out}\n", flush=True)
                    elif key == "a":
                        turned, timed_out = run_turn(
                            sport,
                            latest_pose,
                            turn_rad,
                            args.turn_speed,
                            yaw_tolerance_rad,
                            args.control_period,
                            args.max_turn_time,
                        )
                        print(f"\rleft: {math.degrees(turned):.1f} deg timeout={timed_out}\n", flush=True)
                    elif key == "d":
                        turned, timed_out = run_turn(
                            sport,
                            latest_pose,
                            -turn_rad,
                            args.turn_speed,
                            yaw_tolerance_rad,
                            args.control_period,
                            args.max_turn_time,
                        )
                        print(f"\rright: {math.degrees(turned):.1f} deg timeout={timed_out}\n", flush=True)
                    else:
                        stop_robot(sport)
                        print("\rstop\n", flush=True)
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
        print("Stopped.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
