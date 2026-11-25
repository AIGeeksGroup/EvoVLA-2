#!/usr/bin/env python3
"""Record named Go2 waypoints with pose and a front-camera image."""

import argparse
import csv
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple


SDK_PATH = os.environ.get("UNITREE_SDK_ROOT")
if SDK_PATH and SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_


@dataclass(frozen=True)
class StateSample:
    host_receive_time_ns: int
    robot_sec: int
    robot_nanosec: int
    x_m: float
    y_m: float
    z_m: float
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    qx: float
    qy: float
    qz: float
    qw: float
    vx_mps: float
    vy_mps: float
    vz_mps: float
    yaw_speed_radps: float
    gyro_x_radps: float
    gyro_y_radps: float
    gyro_z_radps: float


@dataclass(frozen=True)
class WaypointRecord:
    index: int
    name: str
    recorded_time_ns: int
    image_file: str
    image_request_start_ns: int
    image_receive_time_ns: int
    image_rpc_latency_ms: float
    host_receive_time_ns: int
    robot_sec: int
    robot_nanosec: int
    x_m: float
    y_m: float
    z_m: float
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    qx: float
    qy: float
    qz: float
    qw: float
    vx_mps: float
    vy_mps: float
    vz_mps: float
    yaw_speed_radps: float
    gyro_x_radps: float
    gyro_y_radps: float
    gyro_z_radps: float


class LatestState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: Optional[StateSample] = None

    def update(self, msg: SportModeState_) -> None:
        sample = StateSample(
            host_receive_time_ns=time.time_ns(),
            robot_sec=int(msg.stamp.sec),
            robot_nanosec=int(msg.stamp.nanosec),
            x_m=float(msg.position[0]),
            y_m=float(msg.position[1]),
            z_m=float(msg.position[2]),
            roll_rad=float(msg.imu_state.rpy[0]),
            pitch_rad=float(msg.imu_state.rpy[1]),
            yaw_rad=float(msg.imu_state.rpy[2]),
            qx=float(msg.imu_state.quaternion[0]),
            qy=float(msg.imu_state.quaternion[1]),
            qz=float(msg.imu_state.quaternion[2]),
            qw=float(msg.imu_state.quaternion[3]),
            vx_mps=float(msg.velocity[0]),
            vy_mps=float(msg.velocity[1]),
            vz_mps=float(msg.velocity[2]),
            yaw_speed_radps=float(msg.yaw_speed),
            gyro_x_radps=float(msg.imu_state.gyroscope[0]),
            gyro_y_radps=float(msg.imu_state.gyroscope[1]),
            gyro_z_radps=float(msg.imu_state.gyroscope[2]),
        )
        with self._lock:
            self._sample = sample

    def get(self) -> Optional[StateSample]:
        with self._lock:
            return self._sample


def default_output_dir() -> Path:
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (Path.home() / "captures" / "waypoint_records") / session_time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Drive Go2 manually and press Enter to record named waypoint poses and images."
    )
    parser.add_argument("--interface", default="eth0", help="Network interface connected to Go2")
    parser.add_argument("--output", type=Path, default=default_output_dir(), help="Output session directory")
    parser.add_argument("--pose-timeout", type=float, default=10.0, help="Seconds to wait for the first pose")
    return parser.parse_args()


def wait_for_state(latest_state: LatestState, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if latest_state.get() is not None:
            return True
        time.sleep(0.05)
    return False


def capture_image_bytes(video: VideoClient) -> Tuple[bytes, int, int, float]:
    request_ns = time.time_ns()
    start_mono = time.monotonic()
    code, data = video.GetImageSample()
    receive_ns = time.time_ns()
    latency_ms = (time.monotonic() - start_mono) * 1000.0
    if code != 0 or not data:
        raise RuntimeError(f"camera request failed, code={code}")
    return bytes(data), request_ns, receive_ns, latency_ms


def waypoint_to_row(record: WaypointRecord) -> dict:
    row = asdict(record)
    row["image_rpc_latency_ms"] = f"{record.image_rpc_latency_ms:.3f}"
    for key, value in list(row.items()):
        if isinstance(value, float) and key != "image_rpc_latency_ms":
            row[key] = f"{value:.9f}"
    return row


def save_waypoints_json(
    path: Path,
    session_time: str,
    interface: str,
    waypoints: List[WaypointRecord],
) -> None:
    payload = {
        "schema": "go2_waypoints_v1",
        "session_time": session_time,
        "interface": interface,
        "waypoint_count": len(waypoints),
        "images_dir": "images",
        "waypoints": [asdict(waypoint) for waypoint in waypoints],
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def build_waypoint_record(
    index: int,
    name: str,
    image_file: str,
    request_ns: int,
    receive_ns: int,
    latency_ms: float,
    state: StateSample,
) -> WaypointRecord:
    return WaypointRecord(
        index=index,
        name=name,
        recorded_time_ns=time.time_ns(),
        image_file=image_file,
        image_request_start_ns=request_ns,
        image_receive_time_ns=receive_ns,
        image_rpc_latency_ms=latency_ms,
        host_receive_time_ns=state.host_receive_time_ns,
        robot_sec=state.robot_sec,
        robot_nanosec=state.robot_nanosec,
        x_m=state.x_m,
        y_m=state.y_m,
        z_m=state.z_m,
        roll_rad=state.roll_rad,
        pitch_rad=state.pitch_rad,
        yaw_rad=state.yaw_rad,
        qx=state.qx,
        qy=state.qy,
        qz=state.qz,
        qw=state.qw,
        vx_mps=state.vx_mps,
        vy_mps=state.vy_mps,
        vz_mps=state.vz_mps,
        yaw_speed_radps=state.yaw_speed_radps,
        gyro_x_radps=state.gyro_x_radps,
        gyro_y_radps=state.gyro_y_radps,
        gyro_z_radps=state.gyro_z_radps,
    )


def main() -> int:
    args = parse_args()
    if args.pose_timeout <= 0:
        print("error: --pose-timeout must be greater than zero", file=sys.stderr)
        return 2

    output_dir = args.output.expanduser().resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=False)
    json_path = output_dir / "waypoints.json"
    csv_path = output_dir / "waypoints.csv"
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")

    ChannelFactoryInitialize(0, args.interface)

    latest_state = LatestState()
    subscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    subscriber.Init(latest_state.update, 10)

    video = VideoClient()
    video.SetTimeout(3.0)
    video.Init()

    print(f"Waiting for rt/sportmodestate on {args.interface}...", flush=True)
    if not wait_for_state(latest_state, args.pose_timeout):
        print(
            f"error: no pose received within {args.pose_timeout:.1f} s; check interface and sport mode",
            file=sys.stderr,
        )
        return 1

    waypoints: List[WaypointRecord] = []
    fieldnames = list(WaypointRecord.__dataclass_fields__.keys())

    print(f"Ready. Output: {output_dir}", flush=True)
    print("Drive manually. Press Enter to capture a waypoint, then type its name. Type q then Enter to quit.", flush=True)

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            csv_file.flush()

            while True:
                line = input("record waypoint> ")
                if line.strip().lower() in ("q", "quit", "exit"):
                    break

                index = len(waypoints) + 1
                default_name = f"point_{index:03d}"

                state = latest_state.get()
                if state is None:
                    print("No pose available yet.", flush=True)
                    continue

                try:
                    image_data, request_ns, receive_ns, latency_ms = capture_image_bytes(video)
                except Exception as exc:
                    print(f"warning: waypoint not saved because image capture failed: {exc}", file=sys.stderr)
                    continue

                name = input(f"name [{default_name}]> ").strip() or default_name
                image_name = f"{index:04d}_{receive_ns}.jpg"
                image_path = image_dir / image_name
                image_path.write_bytes(image_data)
                image_file = f"images/{image_name}"

                record = build_waypoint_record(
                    index=index,
                    name=name,
                    image_file=image_file,
                    request_ns=request_ns,
                    receive_ns=receive_ns,
                    latency_ms=latency_ms,
                    state=state,
                )
                waypoints.append(record)
                writer.writerow(waypoint_to_row(record))
                csv_file.flush()
                save_waypoints_json(json_path, session_time, args.interface, waypoints)

                print(
                    f"#{index} {name!r} saved: x={record.x_m:.3f} m, y={record.y_m:.3f} m, "
                    f"yaw={record.yaw_rad:.3f} rad, image={image_file}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\nInterrupted.", flush=True)
    finally:
        save_waypoints_json(json_path, session_time, args.interface, waypoints)
        if waypoints:
            print(f"Final waypoint file: {json_path}", flush=True)
        else:
            print(f"No waypoints recorded. Empty file: {json_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
