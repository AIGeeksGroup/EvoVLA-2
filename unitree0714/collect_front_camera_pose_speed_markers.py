#!/usr/bin/env python3
"""Collect Go2 front-camera images, pose, velocity, and Enter-key markers."""

import argparse
import csv
import json
import queue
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
class StateSample:
    host_receive_time_ns: int
    robot_sec: int
    robot_nanosec: int
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    vx: float
    vy: float
    vz: float
    yaw_speed: float
    gyro_x: float
    gyro_y: float
    gyro_z: float


@dataclass(frozen=True)
class CapturedSample:
    sample_id: int
    image_file: str
    image_receive_time_ns: int
    state: StateSample


@dataclass(frozen=True)
class MarkerEvent:
    marker_time_ns: int
    state: Optional[StateSample]
    latest_sample: Optional[CapturedSample]


class LatestState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: Optional[StateSample] = None

    def update(self, msg: SportModeState_) -> None:
        sample = StateSample(
            host_receive_time_ns=time.time_ns(),
            robot_sec=int(msg.stamp.sec),
            robot_nanosec=int(msg.stamp.nanosec),
            x=float(msg.position[0]),
            y=float(msg.position[1]),
            z=float(msg.position[2]),
            roll=float(msg.imu_state.rpy[0]),
            pitch=float(msg.imu_state.rpy[1]),
            yaw=float(msg.imu_state.rpy[2]),
            vx=float(msg.velocity[0]),
            vy=float(msg.velocity[1]),
            vz=float(msg.velocity[2]),
            yaw_speed=float(msg.yaw_speed),
            gyro_x=float(msg.imu_state.gyroscope[0]),
            gyro_y=float(msg.imu_state.gyroscope[1]),
            gyro_z=float(msg.imu_state.gyroscope[2]),
        )
        with self._lock:
            self._sample = sample

    def get(self) -> Optional[StateSample]:
        with self._lock:
            return self._sample


class LatestCapturedSample:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: Optional[CapturedSample] = None

    def update(self, sample: CapturedSample) -> None:
        with self._lock:
            self._sample = sample

    def get(self) -> Optional[CapturedSample]:
        with self._lock:
            return self._sample


def default_output_dir() -> Path:
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (Path.home() / "captures" / "marked_capture") / session_time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect Go2 images, pose, velocity at fixed frequency, with Enter-key point markers."
    )
    parser.add_argument("--interface", default="eth0", help="Network interface connected to Go2")
    parser.add_argument("--hz", type=float, default=10.0, help="Target image/state capture frequency")
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output_dir(),
        help="Output session directory",
    )
    parser.add_argument(
        "--pose-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for the first sport-mode state before exiting",
    )
    return parser.parse_args()


def wait_for_state(latest_state: LatestState, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if latest_state.get() is not None:
            return True
        time.sleep(0.05)
    return False


def state_fields(prefix: str = "") -> list:
    return [
        f"{prefix}pose_host_receive_time_ns",
        f"{prefix}pose_robot_sec",
        f"{prefix}pose_robot_nanosec",
        f"{prefix}x_m",
        f"{prefix}y_m",
        f"{prefix}z_m",
        f"{prefix}roll_rad",
        f"{prefix}pitch_rad",
        f"{prefix}yaw_rad",
        f"{prefix}vx_mps",
        f"{prefix}vy_mps",
        f"{prefix}vz_mps",
        f"{prefix}yaw_speed_radps",
        f"{prefix}gyro_x_radps",
        f"{prefix}gyro_y_radps",
        f"{prefix}gyro_z_radps",
    ]


def state_row(sample: Optional[StateSample], prefix: str = "") -> dict:
    if sample is None:
        return {field: "" for field in state_fields(prefix)}
    return {
        f"{prefix}pose_host_receive_time_ns": sample.host_receive_time_ns,
        f"{prefix}pose_robot_sec": sample.robot_sec,
        f"{prefix}pose_robot_nanosec": sample.robot_nanosec,
        f"{prefix}x_m": f"{sample.x:.9f}",
        f"{prefix}y_m": f"{sample.y:.9f}",
        f"{prefix}z_m": f"{sample.z:.9f}",
        f"{prefix}roll_rad": f"{sample.roll:.9f}",
        f"{prefix}pitch_rad": f"{sample.pitch:.9f}",
        f"{prefix}yaw_rad": f"{sample.yaw:.9f}",
        f"{prefix}vx_mps": f"{sample.vx:.9f}",
        f"{prefix}vy_mps": f"{sample.vy:.9f}",
        f"{prefix}vz_mps": f"{sample.vz:.9f}",
        f"{prefix}yaw_speed_radps": f"{sample.yaw_speed:.9f}",
        f"{prefix}gyro_x_radps": f"{sample.gyro_x:.9f}",
        f"{prefix}gyro_y_radps": f"{sample.gyro_y:.9f}",
        f"{prefix}gyro_z_radps": f"{sample.gyro_z:.9f}",
    }


def keyboard_marker_worker(
    latest_state: LatestState,
    latest_sample: LatestCapturedSample,
    marker_queue: "queue.Queue[MarkerEvent]",
    stop_event: threading.Event,
) -> None:
    while not stop_event.is_set():
        line = sys.stdin.readline()
        if line == "":
            return
        marker_queue.put(
            MarkerEvent(
                marker_time_ns=time.time_ns(),
                state=latest_state.get(),
                latest_sample=latest_sample.get(),
            )
        )


def write_marker(
    writer: csv.DictWriter,
    marker_id: int,
    event: MarkerEvent,
) -> None:
    latest = event.latest_sample
    row = {
        "marker_id": marker_id,
        "marker_time_ns": event.marker_time_ns,
        "marker_write_time_ns": time.time_ns(),
        "latest_sample_id": "" if latest is None else latest.sample_id,
        "latest_image_file": "" if latest is None else latest.image_file,
        "latest_image_receive_time_ns": "" if latest is None else latest.image_receive_time_ns,
    }
    row.update(state_row(event.state))
    writer.writerow(row)


def drain_markers(
    marker_queue: "queue.Queue[MarkerEvent]",
    writer: csv.DictWriter,
    marker_id: int,
) -> int:
    while True:
        try:
            event = marker_queue.get_nowait()
        except queue.Empty:
            return marker_id
        marker_id += 1
        write_marker(writer, marker_id, event)
        print(
            f"\nmarker {marker_id}: "
            f"sample={event.latest_sample.sample_id if event.latest_sample else 'none'}",
            flush=True,
        )


def run() -> int:
    args = parse_args()
    if args.hz <= 0:
        print("error: --hz must be greater than zero", file=sys.stderr)
        return 2
    if args.pose_timeout <= 0:
        print("error: --pose-timeout must be greater than zero", file=sys.stderr)
        return 2

    output_dir = args.output.expanduser().resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=False)
    samples_csv_path = output_dir / "samples.csv"
    markers_csv_path = output_dir / "markers.csv"

    ChannelFactoryInitialize(0, args.interface)

    latest_state = LatestState()
    state_subscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    state_subscriber.Init(latest_state.update, 10)

    video = VideoClient()
    video.SetTimeout(3.0)
    video.Init()

    print(f"Waiting for rt/sportmodestate on {args.interface}...", flush=True)
    if not wait_for_state(latest_state, args.pose_timeout):
        print(
            f"error: no state received within {args.pose_timeout:.1f} s; "
            "check the interface and Go2 sport mode",
            file=sys.stderr,
        )
        return 1

    metadata = {
        "interface": args.interface,
        "target_hz": args.hz,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "samples_csv": "samples.csv",
        "markers_csv": "markers.csv",
        "images_dir": "images",
        "marker_key": "Enter",
    }
    (output_dir / "session.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    sample_fieldnames = [
        "sample_id",
        "image_file",
        "image_request_start_ns",
        "image_receive_time_ns",
        "image_rpc_latency_ms",
    ] + state_fields()
    marker_fieldnames = [
        "marker_id",
        "marker_time_ns",
        "marker_write_time_ns",
        "latest_sample_id",
        "latest_image_file",
        "latest_image_receive_time_ns",
    ] + state_fields()

    latest_captured_sample = LatestCapturedSample()
    marker_queue: "queue.Queue[MarkerEvent]" = queue.Queue()
    stop_event = threading.Event()
    keyboard_thread = threading.Thread(
        target=keyboard_marker_worker,
        args=(latest_state, latest_captured_sample, marker_queue, stop_event),
        daemon=True,
    )
    keyboard_thread.start()

    period = 1.0 / args.hz
    captured = 0
    failed = 0
    marker_id = 0
    overruns = 0
    started = time.monotonic()
    next_tick = started

    print(f"Collecting at target {args.hz:g} Hz into {output_dir}", flush=True)
    print("Press Enter to record a numbered marker point. Press Ctrl+C to stop.", flush=True)

    try:
        with samples_csv_path.open("w", newline="", encoding="utf-8") as samples_file, markers_csv_path.open(
            "w", newline="", encoding="utf-8"
        ) as markers_file:
            samples_writer = csv.DictWriter(samples_file, fieldnames=sample_fieldnames)
            markers_writer = csv.DictWriter(markers_file, fieldnames=marker_fieldnames)
            samples_writer.writeheader()
            markers_writer.writeheader()
            samples_file.flush()
            markers_file.flush()

            try:
                while True:
                    marker_id = drain_markers(marker_queue, markers_writer, marker_id)
                    markers_file.flush()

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
                        state = latest_state.get()
                        if state is None:
                            failed += 1
                            print("warning: latest state is unavailable", file=sys.stderr, flush=True)
                        else:
                            image_name = f"{captured:08d}_{receive_time_ns}.jpg"
                            image_path = image_dir / image_name
                            image_path.write_bytes(bytes(data))
                            image_file = f"images/{image_name}"

                            samples_writer.writerow(
                                {
                                    "sample_id": captured,
                                    "image_file": image_file,
                                    "image_request_start_ns": request_start_ns,
                                    "image_receive_time_ns": receive_time_ns,
                                    "image_rpc_latency_ms": f"{latency_ms:.3f}",
                                    **state_row(state),
                                }
                            )
                            samples_file.flush()

                            latest_captured_sample.update(
                                CapturedSample(
                                    sample_id=captured,
                                    image_file=image_file,
                                    image_receive_time_ns=receive_time_ns,
                                    state=state,
                                )
                            )
                            captured += 1

                            if captured % max(1, round(args.hz)) == 0:
                                elapsed = time.monotonic() - started
                                actual_hz = captured / elapsed if elapsed > 0 else 0.0
                                print(
                                    f"captured={captured} markers={marker_id} failed={failed} "
                                    f"actual={actual_hz:.2f} Hz last_rpc={latency_ms:.1f} ms",
                                    flush=True,
                                )

                    marker_id = drain_markers(marker_queue, markers_writer, marker_id)
                    markers_file.flush()

                    next_tick += period
                    after_capture = time.monotonic()
                    if after_capture > next_tick:
                        missed = int((after_capture - next_tick) / period) + 1
                        overruns += missed
                        next_tick += missed * period
            except KeyboardInterrupt:
                pass
            finally:
                marker_id = drain_markers(marker_queue, markers_writer, marker_id)
                markers_file.flush()
    finally:
        stop_event.set()
        elapsed = time.monotonic() - started
        actual_hz = captured / elapsed if elapsed > 0 else 0.0
        print(
            f"\nStopped: captured={captured}, markers={marker_id}, failed={failed}, "
            f"overruns={overruns}, elapsed={elapsed:.1f} s, actual={actual_hz:.2f} Hz",
            flush=True,
        )
        print(f"Data: {output_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
