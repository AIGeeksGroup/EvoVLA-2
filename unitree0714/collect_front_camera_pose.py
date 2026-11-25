#!/usr/bin/env python3
"""Collect Go2 front-camera JPEG images and the latest sport-mode pose."""

import argparse
import csv
import os
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


SDK_PATH = os.environ.get("UNITREE_SDK_ROOT")
if SDK_PATH and SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_


@dataclass(frozen=True)
class PoseSample:
    host_receive_time_ns: int
    robot_sec: int
    robot_nanosec: int
    x: float
    y: float
    yaw: float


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


def parse_args() -> argparse.Namespace:
    default_session = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(
        description="Collect Go2 front-camera images and x/y/yaw without sending motion commands."
    )
    parser.add_argument("--interface", default="eth0", help="Network interface connected to Go2")
    parser.add_argument("--hz", type=float, default=5.0, help="Target capture frequency")
    parser.add_argument(
        "--output",
        type=Path,
        default=(Path.home() / "captures" / "data") / default_session,
        help="Output session directory",
    )
    parser.add_argument(
        "--pose-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for the first pose before exiting",
    )
    return parser.parse_args()


def wait_for_pose(latest_pose: LatestPose, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if latest_pose.get() is not None:
            return True
        time.sleep(0.05)
    return False


def run() -> int:
    args = parse_args()
    if args.hz <= 0:
        print("error: --hz must be greater than zero", file=sys.stderr)
        return 2
    if args.pose_timeout <= 0:
        print("error: --pose-timeout must be greater than zero", file=sys.stderr)
        return 2

    ChannelFactoryInitialize(0, args.interface)

    latest_pose = LatestPose()
    pose_subscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    pose_subscriber.Init(latest_pose.update, 10)

    video = VideoClient()
    video.SetTimeout(3.0)
    video.Init()

    print(f"Waiting for rt/sportmodestate on {args.interface}...", flush=True)
    if not wait_for_pose(latest_pose, args.pose_timeout):
        print(
            f"error: no pose received within {args.pose_timeout:.1f} s; "
            "check the interface and Go2 sport mode",
            file=sys.stderr,
        )
        return 1

    output_dir = args.output.expanduser().resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=False)
    csv_path = output_dir / "poses.csv"

    period = 1.0 / args.hz
    captured = 0
    failed = 0
    overruns = 0
    started = time.monotonic()
    next_tick = started

    fieldnames = [
        "sample_id",
        "image_file",
        "image_request_start_ns",
        "image_receive_time_ns",
        "image_rpc_latency_ms",
        "pose_host_receive_time_ns",
        "pose_robot_sec",
        "pose_robot_nanosec",
        "x_m",
        "y_m",
        "yaw_rad",
    ]

    print(f"Collecting at target {args.hz:g} Hz into {output_dir}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            csv_file.flush()

            while True:
                now = time.monotonic()
                if now < next_tick:
                    time.sleep(next_tick - now)

                request_start_ns = time.time_ns()
                request_start_mono = time.monotonic()
                code, data = video.GetImageSample()
                receive_time_ns = time.time_ns()
                latency_ms = (time.monotonic() - request_start_mono) * 1000.0

                if code != 0 or not data:
                    failed += 1
                    print(f"warning: camera request failed, code={code}", file=sys.stderr, flush=True)
                else:
                    pose = latest_pose.get()
                    if pose is None:
                        failed += 1
                        print("warning: latest pose is unavailable", file=sys.stderr, flush=True)
                    else:
                        image_name = f"{captured:08d}_{receive_time_ns}.jpg"
                        image_path = image_dir / image_name
                        image_path.write_bytes(bytes(data))

                        writer.writerow(
                            {
                                "sample_id": captured,
                                "image_file": f"images/{image_name}",
                                "image_request_start_ns": request_start_ns,
                                "image_receive_time_ns": receive_time_ns,
                                "image_rpc_latency_ms": f"{latency_ms:.3f}",
                                "pose_host_receive_time_ns": pose.host_receive_time_ns,
                                "pose_robot_sec": pose.robot_sec,
                                "pose_robot_nanosec": pose.robot_nanosec,
                                "x_m": f"{pose.x:.9f}",
                                "y_m": f"{pose.y:.9f}",
                                "yaw_rad": f"{pose.yaw:.9f}",
                            }
                        )
                        csv_file.flush()
                        captured += 1

                        if captured % max(1, round(args.hz)) == 0:
                            elapsed = time.monotonic() - started
                            actual_hz = captured / elapsed if elapsed > 0 else 0.0
                            print(
                                f"captured={captured} failed={failed} "
                                f"actual={actual_hz:.2f} Hz last_rpc={latency_ms:.1f} ms",
                                flush=True,
                            )

                next_tick += period
                after_capture = time.monotonic()
                if after_capture > next_tick:
                    missed = int((after_capture - next_tick) / period) + 1
                    overruns += missed
                    next_tick += missed * period
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.monotonic() - started
        actual_hz = captured / elapsed if elapsed > 0 else 0.0
        print(
            f"Stopped: captured={captured}, failed={failed}, overruns={overruns}, "
            f"elapsed={elapsed:.1f} s, actual={actual_hz:.2f} Hz",
            flush=True,
        )
        print(f"Data: {output_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
