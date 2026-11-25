#!/usr/bin/env python3
"""Navigate Go2 through recorded waypoints while capturing images and state."""

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from final_pose_control import (
    STATUS_DEADLINE,
    STATUS_RUNNING,
    STATUS_SETTLE_FAILED,
    STATUS_STUCK,
    STATUS_SUCCEEDED,
    STATUS_UNSAFE,
    FinalPoseConfig,
    FinalPoseController,
    FinalPoseObservation,
)


SDK_PATH = os.environ.get("UNITREE_SDK_ROOT")
if SDK_PATH and SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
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
    vx_mps: float
    vy_mps: float
    vz_mps: float
    yaw_speed_radps: float
    gyro_x_radps: float
    gyro_y_radps: float
    gyro_z_radps: float


@dataclass(frozen=True)
class Waypoint:
    index: int
    name: str
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float


@dataclass(frozen=True)
class CapturedSample:
    sample_id: int
    image_file: str
    image_receive_time_ns: int


class FinalPoseStuckError(RuntimeError):
    """The final-pose controller was active but made no measurable progress."""


class FinalPoseSettleError(RuntimeError):
    """Commands were withdrawn but the measured pose/velocity did not settle."""


class FinalPoseSafetyError(RuntimeError):
    """The final-pose observation was unsafe for a local correction."""


class LatestState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: Optional[StateSample] = None
        self._sample_monotonic: Optional[float] = None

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
            self._sample_monotonic = time.monotonic()

    def get(self) -> Optional[StateSample]:
        with self._lock:
            return self._sample

    def get_with_age(self) -> Tuple[Optional[StateSample], float]:
        with self._lock:
            sample = self._sample
            sample_monotonic = self._sample_monotonic
        if sample is None or sample_monotonic is None:
            return None, math.inf
        return sample, max(0.0, time.monotonic() - sample_monotonic)


def default_output_dir() -> Path:
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (Path.home() / "captures" / "nav_capture") / session_time


def parse_args(
    argv: Optional[List[str]] = None,
    *,
    default_absolute_route: bool = True,
    description: Optional[str] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=description
        or "Navigate through recorded Go2 waypoints and capture images/state at fixed frequency."
    )
    parser.add_argument("--waypoints", type=Path, required=True, help="waypoints.json from go2_waypoint_recorder.py")
    parser.add_argument("--interface", default=None, help="Network interface connected to Go2")
    parser.add_argument("--output", type=Path, default=default_output_dir(), help="Output session directory")
    parser.add_argument("--hz", type=float, default=10.0, help="Capture frequency for images and state")
    parser.add_argument("--control-period", type=float, default=0.05, help="Navigation control period in seconds")
    parser.add_argument("--pose-timeout", type=float, default=10.0, help="Seconds to wait for current pose")

    parser.add_argument(
        "--mode",
        choices=("mcf",),
        default="mcf",
        help="Required existing motion mode. The script verifies mcf and never switches modes.",
    )
    # Accepted for compatibility with older launch commands. Motion mode is now
    # always kept unchanged and these flags have no effect.
    parser.add_argument("--keep-current-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-restore-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--relative-route",
        dest="absolute_route",
        action="store_false",
        help=(
            "Align JSON-relative waypoint displacements to the current start pose."
            + (" This is the default." if not default_absolute_route else "")
        ),
    )
    parser.add_argument(
        "--absolute-route",
        dest="absolute_route",
        action="store_true",
        help=(
            "Use recorded waypoint x/y/yaw as absolute odom targets and stabilize at route start before capture."
            + (" This is the default." if default_absolute_route else "")
        ),
    )
    parser.set_defaults(absolute_route=default_absolute_route)

    parser.add_argument("--position-tolerance", type=float, default=0.05, help="Final position tolerance in meters")
    parser.add_argument("--yaw-tolerance-deg", type=float, default=3.0, help="Final waypoint yaw tolerance")
    parser.add_argument(
        "--heading-tolerance-deg",
        type=float,
        default=10.0,
        help="Pre-turn heading tolerance; drive phase still corrects heading",
    )
    parser.add_argument(
        "--skip-start-check",
        action="store_true",
        help="Start capture immediately without docking and stabilizing at the first route waypoint",
    )

    parser.add_argument("--forward-speed", type=float, default=0.30, help="Max forward speed in m/s")
    parser.add_argument(
        "--min-forward-speed",
        type=float,
        default=0.30,
        help="Minimum effective MCF forward command while driving in m/s",
    )
    parser.add_argument("--turn-speed", type=float, default=0.45, help="Max yaw speed in rad/s")
    parser.add_argument(
        "--min-turn-speed",
        type=float,
        default=0.20,
        help="Minimum effective MCF yaw command when static yaw error remains",
    )
    parser.add_argument("--distance-kp", type=float, default=0.8, help="Forward speed proportional gain")
    parser.add_argument("--turn-kp", type=float, default=1.2, help="Turn proportional gain")
    parser.add_argument("--turn-kd", type=float, default=0.35, help="Measured yaw-rate damping gain")
    parser.add_argument(
        "--turn-accel-limit",
        type=float,
        default=1.5,
        help="Maximum commanded yaw acceleration in rad/s^2",
    )
    parser.add_argument(
        "--turn-response-timeout",
        type=float,
        default=0.50,
        help="Seconds of commanded yaw without measured response before increasing the MCF command floor",
    )
    parser.add_argument(
        "--turn-boost-step",
        type=float,
        default=0.05,
        help="Adaptive MCF yaw-command floor increment in rad/s",
    )
    parser.add_argument(
        "--turn-restart-hysteresis-deg",
        type=float,
        default=1.0,
        help="Minimum yaw margin beyond the inner stop gate before correction restarts",
    )
    parser.add_argument("--drive-heading-kp", type=float, default=1.0, help="Yaw correction gain while driving")
    parser.add_argument(
        "--no-drive-heading-correction",
        action="store_true",
        help="Drive straight after the pre-turn instead of correcting heading during the drive phase",
    )
    parser.add_argument(
        "--max-drive-heading-error-deg",
        type=float,
        default=45.0,
        help="If heading error exceeds this during drive, rotate in place before continuing",
    )

    parser.add_argument("--turn-timeout", type=float, default=60.0, help="Timeout for each turn phase")
    parser.add_argument("--drive-timeout", type=float, default=45.0, help="Timeout for each drive phase")
    parser.add_argument("--settle", type=float, default=0.2, help="Extra seconds to remain stopped after arrival is marked")
    parser.add_argument(
        "--stuck-timeout",
        type=float,
        default=3.0,
        help="Stop a coarse drive/heading phase after this many seconds without progress",
    )
    parser.add_argument(
        "--final-stuck-timeout",
        type=float,
        default=6.0,
        help=(
            "Final-pose per-axis local no-progress timeout; the global envelope timeout is "
            "twice this value and the absolute segment deadline is unchanged"
        ),
    )
    parser.add_argument("--progress-epsilon", type=float, default=0.01, help="Progress needed to reset stuck timer")
    parser.add_argument("--turn-progress-epsilon-deg", type=float, default=1.0, help="Turn progress needed to reset stuck timer")
    parser.add_argument(
        "--final-position-progress-epsilon",
        type=float,
        default=0.002,
        help="Filtered final-position improvement counted as progress in meters",
    )
    parser.add_argument(
        "--final-yaw-progress-epsilon-deg",
        type=float,
        default=0.25,
        help="Filtered final-yaw improvement counted as progress in degrees",
    )
    parser.add_argument(
        "--precision-radius",
        type=float,
        default=0.35,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--precision-speed",
        type=float,
        default=0.30,
        help="Minimum effective MCF speed for the unified position approach in m/s",
    )
    parser.add_argument(
        "--precision-turn-speed",
        type=float,
        default=0.45,
        help="Maximum yaw speed for final smooth alignment in rad/s",
    )
    parser.add_argument(
        "--precision-linear-accel-limit",
        type=float,
        default=1.0,
        help="Maximum vx/vy command acceleration in the final pose loop in m/s^2",
    )
    parser.add_argument(
        "--precision-linear-brake-accel-limit",
        type=float,
        default=3.0,
        help="Maximum controlled vx/vy command deceleration in final BRAKE mode in m/s^2",
    )
    parser.add_argument(
        "--final-yaw-stop-deg",
        type=float,
        default=4.0,
        help="Inner yaw gate used to enter braking before final hold",
    )
    parser.add_argument(
        "--final-yaw-settle-deg",
        type=float,
        default=10.0,
        help="Outer safety ceiling for the final yaw restart/acceptance gates",
    )
    # Kept as hidden no-op arguments so older launch commands still parse. The
    # pulse controller was removed because repeatedly switching vx/vy and
    # calling StopMove made the robot shake.
    parser.add_argument("--precision-pulse-min", type=float, default=0.08, help=argparse.SUPPRESS)
    parser.add_argument("--precision-pulse-max", type=float, default=0.20, help=argparse.SUPPRESS)
    parser.add_argument("--precision-pause", type=float, default=0.20, help=argparse.SUPPRESS)
    parser.add_argument("--precision-timeout", type=float, default=45.0, help="Minimum timeout for one pose-navigation segment")
    parser.add_argument("--stable-duration", type=float, default=0.50, help="Time pose must remain stable before arrival")
    parser.add_argument(
        "--stable-timeout",
        type=float,
        default=3.0,
        help="Maximum stopped observation time for satisfying the stable-arrival gate",
    )
    parser.add_argument(
        "--arrival-position-hysteresis",
        type=float,
        default=0.01,
        help="Extra position margin allowed only while settling after the target tolerance was reached",
    )
    parser.add_argument(
        "--arrival-yaw-hysteresis-deg",
        type=float,
        default=3.0,
        help="Extra yaw margin allowed only while settling after the target tolerance was reached",
    )
    parser.add_argument(
        "--max-pose-correction-passes",
        type=int,
        default=2,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--stable-linear-speed",
        type=float,
        default=0.02,
        help="Maximum measured planar speed during stable arrival in m/s",
    )
    parser.add_argument(
        "--stable-yaw-speed",
        type=float,
        default=0.03,
        help="Maximum measured yaw speed during stable arrival in rad/s",
    )
    parser.add_argument(
        "--stable-min-samples",
        type=int,
        default=3,
        help="Minimum distinct sport-state samples required during stable arrival",
    )
    parser.add_argument(
        "--motion-response-distance",
        type=float,
        default=0.005,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--motion-response-yaw-deg",
        type=float,
        default=0.5,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--motion-response-retries",
        type=int,
        default=3,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--state-max-age",
        type=float,
        default=0.5,
        help="Reject navigation if the latest sportmodestate sample is older than this many seconds",
    )

    parser.add_argument(
        "--return-reverse",
        action="store_true",
        help="After the last waypoint, navigate back through the same route to the first waypoint",
    )
    parser.add_argument(
        "--pair-nav",
        action="store_true",
        help="Navigate only between --from-point and --to-point instead of the full waypoint list",
    )
    parser.add_argument("--from-point", default=None, help="Waypoint index or name for --pair-nav")
    parser.add_argument("--to-point", default=None, help="Waypoint index or name for --pair-nav")
    parser.add_argument("--dry-run", action="store_true", help="Print route and validate current pose without moving")
    return parser.parse_args(argv)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, low: float, high: float) -> float:
    if not all(math.isfinite(item) for item in (value, low, high)):
        raise ValueError("cannot clamp a non-finite navigation value")
    return max(low, min(high, value))


def signed_min_abs(value: float, min_abs: float) -> float:
    if value == 0.0 or abs(value) >= min_abs:
        return value
    return math.copysign(min_abs, value)


def distance_xy(a: StateSample, b: Waypoint) -> float:
    return math.hypot(b.x_m - a.x_m, b.y_m - a.y_m)


def wait_for_state(latest_state: LatestState, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if latest_state.get() is not None:
            return True
        time.sleep(0.05)
    return False


def require_state(latest_state: LatestState, max_age_s: Optional[float] = None) -> StateSample:
    state, age_s = latest_state.get_with_age()
    if state is None:
        raise RuntimeError("current state is unavailable")
    if max_age_s is not None and age_s > max_age_s:
        raise RuntimeError(f"current state is stale; age={age_s:.3f} s > {max_age_s:.3f} s")
    navigation_values = (
        state.x_m,
        state.y_m,
        state.yaw_rad,
        state.vx_mps,
        state.vy_mps,
        state.yaw_speed_radps,
    )
    if not all(math.isfinite(value) for value in navigation_values):
        raise RuntimeError("current navigation state contains a non-finite value")
    return state


def waypoint_from_dict(data: dict, fallback_index: int) -> Waypoint:
    index = int(data.get("index", fallback_index))
    name = str(data.get("name") or f"point_{index:03d}")
    waypoint = Waypoint(
        index=index,
        name=name,
        x_m=float(data["x_m"]),
        y_m=float(data["y_m"]),
        z_m=float(data.get("z_m", 0.0)),
        yaw_rad=float(data["yaw_rad"]),
    )
    if not all(
        math.isfinite(value)
        for value in (waypoint.x_m, waypoint.y_m, waypoint.z_m, waypoint.yaw_rad)
    ):
        raise ValueError(f"waypoint {index}:{name} contains a non-finite pose value")
    return waypoint


def load_waypoints(path: Path) -> Tuple[List[Waypoint], Optional[str], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_waypoints = payload.get("waypoints")
    if raw_waypoints is None:
        raw_waypoints = payload.get("poses")
    if not isinstance(raw_waypoints, list):
        raise ValueError("waypoint file must contain a waypoints or poses list")
    if len(raw_waypoints) < 2:
        raise ValueError("at least two waypoints are required")

    waypoints = [waypoint_from_dict(item, i + 1) for i, item in enumerate(raw_waypoints)]
    interface = payload.get("interface")
    if not isinstance(interface, str) or not interface:
        interface = None
    return waypoints, interface, payload


def find_waypoint(waypoints: List[Waypoint], identifier: str) -> Waypoint:
    wanted = identifier.strip()
    for waypoint in waypoints:
        if str(waypoint.index) == wanted:
            return waypoint
    lowered = wanted.lower()
    for waypoint in waypoints:
        if waypoint.name.lower() == lowered:
            return waypoint
    raise ValueError(f"waypoint {identifier!r} was not found by index or name")


def build_route(args: argparse.Namespace, waypoints: List[Waypoint]) -> List[Waypoint]:
    if args.pair_nav:
        if not args.from_point or not args.to_point:
            raise ValueError("--pair-nav requires both --from-point and --to-point")
        route = [find_waypoint(waypoints, args.from_point), find_waypoint(waypoints, args.to_point)]
    else:
        if args.from_point or args.to_point:
            raise ValueError("--from-point/--to-point are only used when --pair-nav is enabled")
        route = list(waypoints)

    if args.return_reverse:
        route = route + route[-2::-1]
    if len(route) < 2:
        raise ValueError("route must contain at least two waypoints")
    return route


def anchor_route_to_current_pose(recorded_route: List[Waypoint], current: StateSample) -> List[Waypoint]:
    if not recorded_route:
        return []

    anchor = recorded_route[0]
    yaw_offset = wrap_angle(current.yaw_rad - anchor.yaw_rad)
    cos_yaw = math.cos(yaw_offset)
    sin_yaw = math.sin(yaw_offset)
    anchored_route = []

    for waypoint in recorded_route:
        dx = waypoint.x_m - anchor.x_m
        dy = waypoint.y_m - anchor.y_m
        anchored_route.append(
            Waypoint(
                index=waypoint.index,
                name=waypoint.name,
                x_m=current.x_m + dx * cos_yaw - dy * sin_yaw,
                y_m=current.y_m + dx * sin_yaw + dy * cos_yaw,
                z_m=current.z_m + (waypoint.z_m - anchor.z_m),
                yaw_rad=wrap_angle(waypoint.yaw_rad + yaw_offset),
            )
        )

    return anchored_route


def state_fields() -> List[str]:
    return [
        "pose_host_receive_time_ns",
        "pose_robot_sec",
        "pose_robot_nanosec",
        "x_m",
        "y_m",
        "z_m",
        "roll_rad",
        "pitch_rad",
        "yaw_rad",
        "vx_mps",
        "vy_mps",
        "vz_mps",
        "yaw_speed_radps",
        "gyro_x_radps",
        "gyro_y_radps",
        "gyro_z_radps",
    ]


def state_row(state: Optional[StateSample]) -> Dict[str, object]:
    if state is None:
        return {field: "" for field in state_fields()}
    return {
        "pose_host_receive_time_ns": state.host_receive_time_ns,
        "pose_robot_sec": state.robot_sec,
        "pose_robot_nanosec": state.robot_nanosec,
        "x_m": f"{state.x_m:.9f}",
        "y_m": f"{state.y_m:.9f}",
        "z_m": f"{state.z_m:.9f}",
        "roll_rad": f"{state.roll_rad:.9f}",
        "pitch_rad": f"{state.pitch_rad:.9f}",
        "yaw_rad": f"{state.yaw_rad:.9f}",
        "vx_mps": f"{state.vx_mps:.9f}",
        "vy_mps": f"{state.vy_mps:.9f}",
        "vz_mps": f"{state.vz_mps:.9f}",
        "yaw_speed_radps": f"{state.yaw_speed_radps:.9f}",
        "gyro_x_radps": f"{state.gyro_x_radps:.9f}",
        "gyro_y_radps": f"{state.gyro_y_radps:.9f}",
        "gyro_z_radps": f"{state.gyro_z_radps:.9f}",
    }


def status_fields() -> List[str]:
    return [
        "segment_id",
        "phase",
        "from_waypoint_index",
        "from_waypoint_name",
        "to_waypoint_index",
        "to_waypoint_name",
        "target_x_m",
        "target_y_m",
        "target_yaw_rad",
        "distance_to_target_m",
        "heading_error_rad",
        "final_yaw_error_rad",
        "command_vx_mps",
        "command_vy_mps",
        "command_vyaw_radps",
        "final_position_mode",
        "final_yaw_mode",
        "final_position_progress_episode",
        "final_yaw_progress_episode",
        "final_position_progress_filter_m",
        "final_yaw_progress_filter_rad",
        "final_position_progress_anchor_m",
        "final_yaw_progress_anchor_rad",
        "final_position_progress_age_s",
        "final_yaw_progress_age_s",
        "final_position_global_progress_anchor_m",
        "final_yaw_global_progress_anchor_rad",
        "final_position_global_progress_age_s",
        "final_yaw_global_progress_age_s",
        "final_adaptive_yaw_floor_radps",
    ]


def default_status() -> Dict[str, object]:
    return {field: "" for field in status_fields()}


def waypoint_status(segment_id: int, phase: str, source: Waypoint, target: Waypoint) -> Dict[str, object]:
    return {
        "segment_id": segment_id,
        "phase": phase,
        "from_waypoint_index": source.index,
        "from_waypoint_name": source.name,
        "to_waypoint_index": target.index,
        "to_waypoint_name": target.name,
        "target_x_m": f"{target.x_m:.9f}",
        "target_y_m": f"{target.y_m:.9f}",
        "target_yaw_rad": f"{target.yaw_rad:.9f}",
        "distance_to_target_m": "",
        "heading_error_rad": "",
        "final_yaw_error_rad": "",
        "command_vx_mps": "",
        "command_vy_mps": "",
        "command_vyaw_radps": "",
    }


class DataCollector:
    def __init__(self, output_dir: Path, hz: float, latest_state: LatestState) -> None:
        self.output_dir = output_dir
        self.image_dir = output_dir / "images"
        self.hz = hz
        self.latest_state = latest_state
        self._status_lock = threading.Lock()
        self._sample_lock = threading.Lock()
        self._event_lock = threading.Lock()
        self._status = default_status()
        self._latest_sample: Optional[CapturedSample] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sample_id = 0
        self._event_id = 0
        self._failed = 0
        self._overruns = 0
        self._started_mono = 0.0

        self.image_dir.mkdir(parents=True, exist_ok=False)
        self.samples_file = (output_dir / "samples.csv").open("w", newline="", encoding="utf-8")
        self.events_file = (output_dir / "events.csv").open("w", newline="", encoding="utf-8")
        self.samples_writer = csv.DictWriter(
            self.samples_file,
            fieldnames=[
                "sample_id",
                "image_file",
                "image_request_start_ns",
                "image_receive_time_ns",
                "image_rpc_latency_ms",
            ]
            + status_fields()
            + state_fields(),
        )
        self.events_writer = csv.DictWriter(
            self.events_file,
            fieldnames=[
                "event_id",
                "event_type",
                "event_time_ns",
                "note",
                "latest_sample_id",
                "latest_image_file",
                "latest_image_receive_time_ns",
                "waypoint_index",
                "waypoint_name",
            ]
            + status_fields()
            + state_fields(),
        )
        self.samples_writer.writeheader()
        self.events_writer.writeheader()
        self.samples_file.flush()
        self.events_file.flush()

    def update_status(self, **updates: object) -> None:
        with self._status_lock:
            self._status.update(updates)

    def replace_status(self, status: Dict[str, object]) -> None:
        complete = default_status()
        complete.update(status)
        with self._status_lock:
            self._status = complete

    def current_status(self) -> Dict[str, object]:
        with self._status_lock:
            return dict(self._status)

    def latest_sample(self) -> Optional[CapturedSample]:
        with self._sample_lock:
            return self._latest_sample

    def wait_for_first_sample(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.latest_sample() is not None:
                return True
            if self._thread is not None and not self._thread.is_alive():
                return False
            time.sleep(0.02)
        return self.latest_sample() is not None

    def start(self) -> None:
        self._started_mono = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="nav_capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def close(self) -> None:
        self.samples_file.close()
        self.events_file.close()

    def summary(self) -> str:
        elapsed = time.monotonic() - self._started_mono if self._started_mono else 0.0
        actual_hz = self._sample_id / elapsed if elapsed > 0.0 else 0.0
        return (
            f"captured={self._sample_id}, events={self._event_id}, failed={self._failed}, "
            f"overruns={self._overruns}, elapsed={elapsed:.1f}s, actual={actual_hz:.2f}Hz"
        )

    def record_event(self, event_type: str, waypoint: Optional[Waypoint] = None, note: str = "") -> None:
        state = self.latest_state.get()
        latest = self.latest_sample()
        status = self.current_status()
        with self._event_lock:
            self._event_id += 1
            row = {
                "event_id": self._event_id,
                "event_type": event_type,
                "event_time_ns": time.time_ns(),
                "note": note,
                "latest_sample_id": "" if latest is None else latest.sample_id,
                "latest_image_file": "" if latest is None else latest.image_file,
                "latest_image_receive_time_ns": "" if latest is None else latest.image_receive_time_ns,
                "waypoint_index": "" if waypoint is None else waypoint.index,
                "waypoint_name": "" if waypoint is None else waypoint.name,
            }
            row.update(status)
            row.update(state_row(state))
            self.events_writer.writerow(row)
            self.events_file.flush()

    def _run(self) -> None:
        video = VideoClient()
        video.SetTimeout(3.0)
        video.Init()

        period = 1.0 / self.hz
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)

            request_start_ns = time.time_ns()
            request_start_mono = time.monotonic()
            code, data = video.GetImageSample()
            receive_time_ns = time.time_ns()
            latency_ms = (time.monotonic() - request_start_mono) * 1000.0

            if code != 0 or not data:
                self._failed += 1
                print(f"warning: camera request failed, code={code}", file=sys.stderr, flush=True)
            else:
                state = self.latest_state.get()
                if state is None:
                    self._failed += 1
                    print("warning: latest state is unavailable", file=sys.stderr, flush=True)
                else:
                    image_name = f"{self._sample_id:08d}_{receive_time_ns}.jpg"
                    image_path = self.image_dir / image_name
                    image_path.write_bytes(bytes(data))
                    image_file = f"images/{image_name}"
                    row = {
                        "sample_id": self._sample_id,
                        "image_file": image_file,
                        "image_request_start_ns": request_start_ns,
                        "image_receive_time_ns": receive_time_ns,
                        "image_rpc_latency_ms": f"{latency_ms:.3f}",
                    }
                    row.update(self.current_status())
                    row.update(state_row(state))
                    self.samples_writer.writerow(row)
                    self.samples_file.flush()

                    with self._sample_lock:
                        self._latest_sample = CapturedSample(
                            sample_id=self._sample_id,
                            image_file=image_file,
                            image_receive_time_ns=receive_time_ns,
                        )
                    self._sample_id += 1

            next_tick += period
            after_capture = time.monotonic()
            if after_capture > next_tick:
                missed = int((after_capture - next_tick) / period) + 1
                self._overruns += missed
                next_tick += missed * period


class NoCaptureCollector:
    def update_status(self, **updates: object) -> None:
        return

    def replace_status(self, status: Dict[str, object]) -> None:
        return

    def record_event(self, event_type: str, waypoint: Optional[Waypoint] = None, note: str = "") -> None:
        return


def require_motion_mode(expected_mode: str) -> None:
    switcher = MotionSwitcherClient()
    switcher.SetTimeout(5.0)
    switcher.Init()
    code, payload = switcher.CheckMode()
    print(f"Motion mode check: code={code}, payload={payload}", flush=True)
    if code != 0 or not payload:
        raise RuntimeError(f"unable to verify motion mode; code={code}, payload={payload}")
    current_mode = payload.get("name")
    if current_mode != expected_mode:
        raise RuntimeError(
            f"motion mode must already be {expected_mode!r}; current mode is {current_mode!r}. "
            "The script will not switch motion modes."
        )


def stop_robot(sport: SportClient) -> None:
    try:
        sport.StopMove()
        time.sleep(0.05)
        sport.Move(0.0, 0.0, 0.0)
    except Exception as exc:
        print(f"warning: failed to stop robot cleanly: {type(exc).__name__}: {exc}", file=sys.stderr)


def send_move(
    sport: SportClient,
    collector: DataCollector,
    vx: float,
    vy: float,
    vyaw: float,
    distance_to_target: float,
    heading_error: float,
    final_yaw_error: float,
) -> None:
    collector.update_status(
        distance_to_target_m=f"{distance_to_target:.9f}",
        heading_error_rad=f"{heading_error:.9f}",
        final_yaw_error_rad=f"{final_yaw_error:.9f}",
        command_vx_mps=f"{vx:.9f}",
        command_vy_mps=f"{vy:.9f}",
        command_vyaw_radps=f"{vyaw:.9f}",
    )
    code = sport.Move(vx, vy, vyaw)
    if code != 0:
        raise RuntimeError(f"failed to send Move command; code={code}")


def run_drive_to_waypoint(
    sport: SportClient,
    latest_state: LatestState,
    collector: DataCollector,
    target_waypoint: Waypoint,
    tolerance_m: float,
    near_target_handoff_m: float,
    max_forward_speed: float,
    min_forward_speed: float,
    max_turn_speed: float,
    min_turn_speed: float,
    distance_kp: float,
    heading_kp: float,
    period: float,
    timeout: float,
    stuck_timeout: float,
    progress_epsilon_m: float,
    turn_progress_epsilon_rad: float,
    max_drive_heading_error_rad: float,
    correct_heading: bool,
    state_max_age: float,
) -> None:
    deadline = time.monotonic() + timeout
    best_distance = math.inf
    best_heading_error = math.inf
    last_progress_time = time.monotonic()
    rotate_only = False
    rotate_only_exit_error_rad = max_drive_heading_error_rad * 0.6
    next_status_time = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        state = require_state(latest_state, state_max_age)
        dx = target_waypoint.x_m - state.x_m
        dy = target_waypoint.y_m - state.y_m
        dist = math.hypot(dx, dy)
        target_heading = math.atan2(dy, dx) if dist > 1e-6 else state.yaw_rad
        heading_error = wrap_angle(target_heading - state.yaw_rad)
        final_yaw_error = wrap_angle(target_waypoint.yaw_rad - state.yaw_rad)

        reached_inner_gate = dist <= tolerance_m
        crossed_target_inside_outer_gate = (
            dist <= near_target_handoff_m
            and abs(heading_error) >= max_drive_heading_error_rad
        )
        if reached_inner_gate or crossed_target_inside_outer_gate:
            send_move(sport, collector, 0.0, 0.0, 0.0, dist, heading_error, final_yaw_error)
            return

        now = time.monotonic()
        if correct_heading:
            if rotate_only:
                if abs(heading_error) <= rotate_only_exit_error_rad:
                    rotate_only = False
                    best_distance = dist
                    last_progress_time = now
            elif abs(heading_error) >= max_drive_heading_error_rad:
                rotate_only = True
                best_heading_error = abs(heading_error)
                last_progress_time = now

        if rotate_only:
            if abs(heading_error) < best_heading_error - turn_progress_epsilon_rad:
                best_heading_error = abs(heading_error)
                last_progress_time = now
            if stuck_timeout > 0.0 and now - last_progress_time >= stuck_timeout:
                stop_robot(sport)
                raise TimeoutError(
                    f"drive heading turn stuck; heading_error={math.degrees(heading_error):.2f} deg"
                )
            vx = 0.0
            vyaw = clamp(heading_kp * heading_error, -max_turn_speed, max_turn_speed)
            vyaw = signed_min_abs(vyaw, min_turn_speed)
        else:
            if dist < best_distance - progress_epsilon_m:
                best_distance = dist
                last_progress_time = now
            if stuck_timeout > 0.0 and now - last_progress_time >= stuck_timeout:
                stop_robot(sport)
                raise TimeoutError(f"drive stuck; distance_to_target={dist:.3f} m")
            vx = clamp(distance_kp * dist, min_forward_speed, max_forward_speed)
            if correct_heading:
                vyaw = clamp(heading_kp * heading_error, -max_turn_speed, max_turn_speed)
            else:
                vyaw = 0.0

        if now >= next_status_time:
            print(
                f"drive: target={target_waypoint.index}:{target_waypoint.name} "
                f"dist={dist:.3f} m, heading_error={math.degrees(heading_error):.1f} deg, "
                f"vx={vx:.3f}, wz={vyaw:.3f}, rotate_only={rotate_only}",
                flush=True,
            )
            next_status_time = now + 1.0
        send_move(sport, collector, vx, 0.0, vyaw, dist, heading_error, final_yaw_error)
        time.sleep(period)

    stop_robot(sport)
    state = require_state(latest_state, state_max_age)
    raise TimeoutError(f"drive timed out; distance_to_target={distance_xy(state, target_waypoint):.3f} m")


def build_final_pose_config(args: argparse.Namespace, deadline: float) -> FinalPoseConfig:
    """Map CLI values to the final controller's independently testable contract."""

    position_stop_m = max(0.01, args.position_tolerance * 0.75)
    position_restart_m = args.position_tolerance + args.arrival_position_hysteresis
    requested_yaw_restart_deg = max(
        args.final_yaw_stop_deg + args.turn_restart_hysteresis_deg,
        args.yaw_tolerance_deg + args.arrival_yaw_hysteresis_deg,
    )
    yaw_restart_deg = min(args.final_yaw_settle_deg, requested_yaw_restart_deg)

    return FinalPoseConfig(
        position_stop_m=position_stop_m,
        position_restart_m=position_restart_m,
        yaw_stop_rad=math.radians(args.final_yaw_stop_deg),
        yaw_restart_rad=math.radians(yaw_restart_deg),
        stable_duration_s=args.stable_duration,
        settle_timeout_s=args.stable_timeout,
        stable_linear_speed_mps=args.stable_linear_speed,
        stable_yaw_speed_radps=args.stable_yaw_speed,
        min_stable_samples=args.stable_min_samples,
        max_stable_sample_gap_s=min(
            args.state_max_age,
            max(0.10, args.control_period * 3.0),
        ),
        min_translation_speed_mps=args.precision_speed,
        max_translation_speed_mps=args.forward_speed,
        max_yaw_speed_radps=args.precision_turn_speed,
        min_yaw_speed_radps=args.min_turn_speed,
        distance_kp=args.distance_kp,
        yaw_kp=args.turn_kp,
        yaw_kd=args.turn_kd,
        linear_accel_limit_mps2=args.precision_linear_accel_limit,
        linear_brake_accel_limit_mps2=args.precision_linear_brake_accel_limit,
        yaw_accel_limit_radps2=args.turn_accel_limit,
        control_period_s=args.control_period,
        yaw_response_timeout_s=args.turn_response_timeout,
        yaw_boost_step_radps=args.turn_boost_step,
        stuck_timeout_s=args.final_stuck_timeout,
        position_progress_epsilon_m=args.final_position_progress_epsilon,
        yaw_progress_epsilon_rad=math.radians(args.final_yaw_progress_epsilon_deg),
        max_correction_distance_m=max(
            args.precision_radius,
            position_restart_m + 0.01,
        ),
        deadline_s=deadline,
    )


def run_final_pose_closed_loop(
    sport: SportClient,
    latest_state: LatestState,
    collector: DataCollector,
    target_waypoint: Waypoint,
    args: argparse.Namespace,
    deadline: float,
) -> None:
    """Continuously converge x/y/yaw, brake, and verify physical stability.

    Position and yaw each move through CORRECT -> BRAKE -> HOLD.  A HOLD axis
    immediately returns to CORRECT when its raw error crosses the restart
    gate.  Normal transitions keep sending Move commands (including zeros);
    StopMove is reserved for a terminal fault or the outer safety cleanup.
    """

    config = build_final_pose_config(args, deadline)
    controller = FinalPoseController(config)
    next_status_time = time.monotonic()

    print(
        f"coupled final pose: target={target_waypoint.index}:{target_waypoint.name}, "
        f"position stop/restart={config.position_stop_m:.3f}/{config.position_restart_m:.3f} m, "
        f"yaw stop/restart={math.degrees(config.yaw_stop_rad):.1f}/"
        f"{math.degrees(config.yaw_restart_rad):.1f} deg, "
        f"stable speed gates={args.stable_linear_speed:.3f} m/s, "
        f"{args.stable_yaw_speed:.3f} rad/s for {args.stable_duration:.2f} s, "
        f"fresh-state limit={config.max_stable_sample_gap_s:.2f} s, "
        f"per-axis local/global watchdog={config.stuck_timeout_s:.1f}/"
        f"{config.stuck_timeout_s * 2.0:.1f} s at "
        f"{config.position_progress_epsilon_m * 1000.0:.1f} mm/"
        f"{math.degrees(config.yaw_progress_epsilon_rad):.2f} deg filtered progress",
        flush=True,
    )

    while True:
        try:
            # Final docking uses a stricter freshness limit than coarse travel
            # so a retained non-zero MCF command cannot continue for the full
            # global state-age allowance after DDS updates stop.
            state = require_state(latest_state, config.max_stable_sample_gap_s)
        except Exception:
            stop_robot(sport)
            raise
        dx = target_waypoint.x_m - state.x_m
        dy = target_waypoint.y_m - state.y_m
        dist = math.hypot(dx, dy)
        yaw_error = wrap_angle(target_waypoint.yaw_rad - state.yaw_rad)
        cos_yaw = math.cos(state.yaw_rad)
        sin_yaw = math.sin(state.yaw_rad)
        error_forward = cos_yaw * dx + sin_yaw * dy
        error_left = -sin_yaw * dx + cos_yaw * dy
        planar_speed = math.hypot(state.vx_mps, state.vy_mps)
        now = time.monotonic()

        observation = FinalPoseObservation(
            # Robot time prevents a replayed/duplicate DDS payload from being
            # counted as a new physical-stability observation merely because
            # its host callback ran again.
            sample_id=state.robot_sec * 1_000_000_000 + state.robot_nanosec,
            distance_m=dist,
            error_forward_m=error_forward,
            error_left_m=error_left,
            yaw_error_rad=yaw_error,
            planar_speed_mps=planar_speed,
            yaw_speed_radps=state.yaw_speed_radps,
        )
        decision = controller.step(observation, now)
        position_progress_age = controller.position_progress_age(now)
        yaw_progress_age = controller.yaw_progress_age(now)
        position_global_progress_age = controller.global_position_progress_age(now)
        yaw_global_progress_age = controller.global_yaw_progress_age(now)

        collector.update_status(
            phase=decision.phase,
            distance_to_target_m=f"{dist:.9f}",
            heading_error_rad="",
            final_yaw_error_rad=f"{yaw_error:.9f}",
            command_vx_mps=f"{decision.vx_mps:.9f}",
            command_vy_mps=f"{decision.vy_mps:.9f}",
            command_vyaw_radps=f"{decision.vyaw_radps:.9f}",
            final_position_mode=decision.position_mode,
            final_yaw_mode=decision.yaw_mode,
            final_position_progress_episode=controller.position_progress_episode,
            final_yaw_progress_episode=controller.yaw_progress_episode,
            final_position_progress_filter_m=f"{controller.position_progress_filter:.9f}",
            final_yaw_progress_filter_rad=f"{controller.yaw_progress_filter:.9f}",
            final_position_progress_anchor_m=f"{controller.position_progress_anchor:.9f}",
            final_yaw_progress_anchor_rad=f"{controller.yaw_progress_anchor:.9f}",
            final_position_progress_age_s=f"{position_progress_age:.6f}",
            final_yaw_progress_age_s=f"{yaw_progress_age:.6f}",
            final_position_global_progress_anchor_m=(
                f"{controller.global_position_progress_anchor:.9f}"
            ),
            final_yaw_global_progress_anchor_rad=(
                f"{controller.global_yaw_progress_anchor:.9f}"
            ),
            final_position_global_progress_age_s=(
                f"{position_global_progress_age:.6f}"
            ),
            final_yaw_global_progress_age_s=f"{yaw_global_progress_age:.6f}",
            final_adaptive_yaw_floor_radps=(
                f"{decision.adaptive_min_yaw_speed_radps:.9f}"
            ),
        )

        if decision.status == STATUS_RUNNING:
            send_move(
                sport,
                collector,
                decision.vx_mps,
                decision.vy_mps,
                decision.vyaw_radps,
                dist,
                0.0,
                yaw_error,
            )
        elif decision.status == STATUS_SUCCEEDED:
            # The controller only succeeds after distinct fresh samples have
            # continuously satisfied pose, speed, and zero-command gates.
            send_move(sport, collector, 0.0, 0.0, 0.0, dist, 0.0, yaw_error)
        else:
            stop_robot(sport)
            details = (
                f"distance_to_target={dist:.3f} m, "
                f"yaw_error={math.degrees(yaw_error):.2f} deg, "
                f"planar_speed={planar_speed:.3f} m/s, "
                f"yaw_speed={state.yaw_speed_radps:.3f} rad/s, "
                f"modes=({decision.position_mode},{decision.yaw_mode}), "
                f"progress_episodes=(p{controller.position_progress_episode},"
                f"y{controller.yaw_progress_episode}), "
                f"progress_anchors=({controller.position_progress_anchor:.3f} m,"
                f"{math.degrees(controller.yaw_progress_anchor):.2f} deg), "
                f"progress_ages=({position_progress_age:.2f},"
                f"{yaw_progress_age:.2f}) s, "
                f"global_progress_anchors=("
                f"{controller.global_position_progress_anchor:.3f} m,"
                f"{math.degrees(controller.global_yaw_progress_anchor):.2f} deg), "
                f"global_progress_ages=({position_global_progress_age:.2f},"
                f"{yaw_global_progress_age:.2f}) s, "
                f"reason={decision.reason}"
            )
            if decision.status == STATUS_DEADLINE:
                raise TimeoutError(f"final pose convergence timed out; {details}")
            if decision.status == STATUS_STUCK:
                raise FinalPoseStuckError(
                    f"final pose correction axis made no measurable filtered progress; {details}"
                )
            if decision.status == STATUS_SETTLE_FAILED:
                raise FinalPoseSettleError(f"final pose did not remain physically stable; {details}")
            if decision.status == STATUS_UNSAFE:
                raise FinalPoseSafetyError(f"unsafe final pose observation; {details}")
            raise RuntimeError(f"unexpected final pose controller status={decision.status}; {details}")

        # Send the newly selected motion/braking command before synchronous
        # console or event I/O, which can occasionally block.
        for event in decision.events:
            collector.record_event(
                "final_pose_transition",
                target_waypoint,
                note=(
                    f"{event}; position_mode={decision.position_mode}; "
                    f"yaw_mode={decision.yaw_mode}; "
                    f"stable_samples={decision.stable_sample_count}; "
                    f"progress_episode=(p{controller.position_progress_episode},"
                    f"y{controller.yaw_progress_episode}); "
                    f"progress_age_s=({position_progress_age:.3f},"
                    f"{yaw_progress_age:.3f}); "
                    f"global_progress_age_s=({position_global_progress_age:.3f},"
                    f"{yaw_global_progress_age:.3f})"
                ),
            )
            if event.startswith("yaw_floor_boost:"):
                print(
                    f"turn response boost: target={target_waypoint.index}:{target_waypoint.name} "
                    f"yaw_error={math.degrees(yaw_error):.2f} deg, {event}",
                    flush=True,
                )
            else:
                print(
                    f"final pose transition: target={target_waypoint.index}:{target_waypoint.name} "
                    f"event={event}, dist={dist:.3f} m, "
                    f"yaw_error={math.degrees(yaw_error):.2f} deg, "
                    f"speed=({planar_speed:.3f}, {state.yaw_speed_radps:.3f})",
                    flush=True,
                )

        if decision.status == STATUS_SUCCEEDED:
            print(
                f"final pose stable: target={target_waypoint.index}:{target_waypoint.name}, "
                f"dist={dist:.3f} m, yaw_error={math.degrees(yaw_error):.2f} deg, "
                f"speed=({planar_speed:.3f} m/s, {state.yaw_speed_radps:.3f} rad/s), "
                f"samples={decision.stable_sample_count}, "
                f"duration={decision.stable_elapsed_s:.2f} s",
                flush=True,
            )
            return

        if now >= next_status_time:
            print(
                f"final pose: target={target_waypoint.index}:{target_waypoint.name} "
                f"dist={dist:.3f} m, yaw_error={math.degrees(yaw_error):.1f} deg, "
                f"speed=({planar_speed:.3f}, {state.yaw_speed_radps:.3f}), "
                f"cmd=({decision.vx_mps:.3f}, {decision.vy_mps:.3f}, {decision.vyaw_radps:.3f}), "
                f"mode=({decision.position_mode},{decision.yaw_mode}), "
                f"stable={decision.stable_elapsed_s:.2f}s/{decision.stable_sample_count} samples, "
                f"yaw_floor={decision.adaptive_min_yaw_speed_radps:.3f}, "
                f"progress=(p{controller.position_progress_episode}:"
                f"{controller.position_progress_anchor:.3f}m/"
                f"{position_progress_age:.1f}s, y{controller.yaw_progress_episode}:"
                f"{math.degrees(controller.yaw_progress_anchor):.2f}deg/"
                f"{yaw_progress_age:.1f}s), "
                f"global_age=({position_global_progress_age:.1f},"
                f"{yaw_global_progress_age:.1f})s",
                flush=True,
            )
            next_status_time = now + 1.0
        time.sleep(args.control_period)


def run_smooth_pose_navigation(
    sport: SportClient,
    latest_state: LatestState,
    collector: DataCollector,
    target_waypoint: Waypoint,
    args: argparse.Namespace,
) -> None:
    initial_state = require_state(latest_state, args.state_max_age)
    initial_distance = distance_xy(initial_state, target_waypoint)
    expected_drive_time = initial_distance / max(0.05, args.precision_speed)
    segment_timeout = max(
        args.precision_timeout,
        args.drive_timeout,
        args.turn_timeout,
        expected_drive_time * 2.0 + 15.0,
    )
    deadline = time.monotonic() + segment_timeout
    stable_position_tolerance = args.position_tolerance + args.arrival_position_hysteresis
    # Aim slightly inside the published arrival radius so pose noise during the
    # subsequent yaw turn does not immediately cross the boundary again.
    approach_tolerance = max(0.01, args.position_tolerance * 0.75)
    state = require_state(latest_state, args.state_max_age)
    dx = target_waypoint.x_m - state.x_m
    dy = target_waypoint.y_m - state.y_m
    dist = math.hypot(dx, dy)

    # Phase 1: reach the position once. This phase is never re-entered after
    # the final-yaw turn; otherwise centimeter-level odometry noise can put the
    # target just behind the robot and provoke a nearly 180-degree correction.
    if dist > args.position_tolerance:
        collector.update_status(phase="smooth_position_approach")
        print(
            f"smooth position approach: target={target_waypoint.index}:{target_waypoint.name} "
            f"dist={distance_xy(require_state(latest_state, args.state_max_age), target_waypoint):.3f} m, "
            f"vx={args.precision_speed:.3f}",
            flush=True,
        )
        run_drive_to_waypoint(
            sport=sport,
            latest_state=latest_state,
            collector=collector,
            target_waypoint=target_waypoint,
            tolerance_m=approach_tolerance,
            near_target_handoff_m=stable_position_tolerance,
            max_forward_speed=args.forward_speed,
            min_forward_speed=max(args.min_forward_speed, args.precision_speed),
            max_turn_speed=args.turn_speed,
            min_turn_speed=args.min_turn_speed,
            distance_kp=args.distance_kp,
            heading_kp=args.drive_heading_kp,
            period=args.control_period,
            timeout=max(args.control_period, deadline - time.monotonic()),
            stuck_timeout=args.stuck_timeout,
            progress_epsilon_m=min(args.progress_epsilon, 0.005),
            turn_progress_epsilon_rad=math.radians(args.turn_progress_epsilon_deg),
            max_drive_heading_error_rad=math.radians(args.max_drive_heading_error_deg),
            correct_heading=not args.no_drive_heading_correction,
            state_max_age=args.state_max_age,
        )

    # Phase 2 never hands control between independent yaw, translation, and
    # stability routines. One controller continuously owns x/y/yaw, can
    # re-enter correction after any rebound, and only reports arrival after
    # fresh DDS samples prove that both pose and measured velocity are stable.
    run_final_pose_closed_loop(
        sport=sport,
        latest_state=latest_state,
        collector=collector,
        target_waypoint=target_waypoint,
        args=args,
        deadline=deadline,
    )


def navigate_segment(
    sport: SportClient,
    latest_state: LatestState,
    collector: DataCollector,
    source: Waypoint,
    target: Waypoint,
    segment_id: int,
    args: argparse.Namespace,
) -> None:
    status = waypoint_status(segment_id, "smooth_pose_navigation", source, target)
    collector.replace_status(status)
    collector.record_event("segment_start", target, note=f"{source.name} -> {target.name}")
    print(
        f"segment {segment_id}: {source.index}:{source.name} -> {target.index}:{target.name}",
        flush=True,
    )

    # The coarse approach hands off with a zero Move command, without calling
    # StopMove. The coupled final loop then remains the sole owner until pose
    # and measured velocity have continuously satisfied the arrival gates.
    run_smooth_pose_navigation(sport, latest_state, collector, target, args)

    state = require_state(latest_state, args.state_max_age)
    collector.update_status(
        phase="arrived",
        distance_to_target_m=f"{distance_xy(state, target):.9f}",
        final_yaw_error_rad=f"{wrap_angle(target.yaw_rad - state.yaw_rad):.9f}",
        command_vx_mps=f"{0.0:.9f}",
        command_vy_mps=f"{0.0:.9f}",
        command_vyaw_radps=f"{0.0:.9f}",
    )
    # Continuous fixed-rate capture remains active. This event is only a marker
    # that the pose has passed the configured position/yaw/stability gates.
    collector.record_event("arrive_waypoint", target)
    if args.settle > 0.0:
        time.sleep(args.settle)
    print(
        f"arrived {target.index}:{target.name}: distance={distance_xy(state, target):.3f} m, "
        f"yaw_error={math.degrees(abs(wrap_angle(target.yaw_rad - state.yaw_rad))):.2f} deg",
        flush=True,
    )


def print_route(route: List[Waypoint]) -> None:
    print("Route:", flush=True)
    for i, waypoint in enumerate(route):
        prefix = "  start" if i == 0 else f"  {i:02d}"
        print(
            f"{prefix}: {waypoint.index}:{waypoint.name} "
            f"x={waypoint.x_m:.3f}, y={waypoint.y_m:.3f}, yaw={waypoint.yaw_rad:.3f}",
            flush=True,
        )


def validate_args(args: argparse.Namespace) -> None:
    for name, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"--{name.replace('_', '-')} must be finite")
    if args.hz <= 0.0:
        raise ValueError("--hz must be greater than zero")
    if args.control_period <= 0.0:
        raise ValueError("--control-period must be greater than zero")
    if args.forward_speed <= 0.0 or args.min_forward_speed < 0.0:
        raise ValueError("forward speeds must be positive")
    if max(args.min_forward_speed, args.precision_speed) > args.forward_speed:
        raise ValueError("effective minimum forward speed cannot exceed --forward-speed")
    if args.turn_speed <= 0.0 or args.min_turn_speed < 0.0:
        raise ValueError("turn speeds must be positive")
    if args.min_turn_speed > min(args.turn_speed, args.precision_turn_speed):
        raise ValueError("--min-turn-speed cannot exceed either yaw speed limit")
    if (
        args.distance_kp <= 0.0
        or args.turn_kp <= 0.0
        or args.turn_kd < 0.0
        or args.turn_accel_limit <= 0.0
        or args.turn_response_timeout <= 0.0
        or args.turn_boost_step <= 0.0
        or args.turn_restart_hysteresis_deg <= 0.0
        or args.drive_heading_kp < 0.0
    ):
        raise ValueError("navigation gains are invalid")
    if args.turn_timeout <= 0.0 or args.drive_timeout <= 0.0:
        raise ValueError("navigation timeouts must be greater than zero")
    if args.settle < 0.0 or args.stuck_timeout < 0.0:
        raise ValueError("--settle and --stuck-timeout cannot be negative")
    if args.final_stuck_timeout <= 0.0:
        raise ValueError("--final-stuck-timeout must be greater than zero")
    if args.position_tolerance <= 0.0:
        raise ValueError("--position-tolerance must be greater than zero")
    if args.yaw_tolerance_deg <= 0.0 or args.heading_tolerance_deg <= 0.0:
        raise ValueError("yaw tolerances must be greater than zero")
    if args.precision_speed <= 0.0 or args.precision_turn_speed <= 0.0:
        raise ValueError("precision speeds must be greater than zero")
    if (
        args.precision_linear_accel_limit <= 0.0
        or args.precision_linear_brake_accel_limit <= 0.0
    ):
        raise ValueError("precision linear acceleration limits must be greater than zero")
    if args.precision_timeout <= 0.0:
        raise ValueError("--precision-timeout must be greater than zero")
    if (
        args.stable_duration < 0.0
        or args.stable_timeout <= 0.0
        or args.stable_linear_speed < 0.0
        or args.stable_yaw_speed < 0.0
        or args.stable_min_samples < 2
    ):
        raise ValueError("stable arrival values are invalid")
    if args.stable_timeout < args.stable_duration:
        raise ValueError("--stable-timeout cannot be shorter than --stable-duration")
    if args.arrival_position_hysteresis < 0.0 or args.arrival_yaw_hysteresis_deg < 0.0:
        raise ValueError("arrival hysteresis values cannot be negative")
    position_stop_m = max(0.01, args.position_tolerance * 0.75)
    position_restart_m = args.position_tolerance + args.arrival_position_hysteresis
    if position_restart_m <= position_stop_m:
        raise ValueError("final position restart gate must exceed its inner stop gate")
    if args.max_pose_correction_passes < 0:
        raise ValueError("--max-pose-correction-passes cannot be negative")
    if args.progress_epsilon <= 0.0 or args.turn_progress_epsilon_deg <= 0.0:
        raise ValueError("navigation progress epsilons must be greater than zero")
    if (
        args.final_position_progress_epsilon <= 0.0
        or args.final_yaw_progress_epsilon_deg <= 0.0
    ):
        raise ValueError("final-pose progress epsilons must be greater than zero")
    if args.final_yaw_stop_deg <= 0.0 or args.final_yaw_settle_deg <= args.final_yaw_stop_deg:
        raise ValueError("final yaw stop/settle gates are invalid")
    yaw_restart_deg = min(
        args.final_yaw_settle_deg,
        max(
            args.final_yaw_stop_deg + args.turn_restart_hysteresis_deg,
            args.yaw_tolerance_deg + args.arrival_yaw_hysteresis_deg,
        ),
    )
    if yaw_restart_deg <= args.final_yaw_stop_deg:
        raise ValueError("final yaw restart gate must exceed --final-yaw-stop-deg")
    if args.state_max_age <= 0.0:
        raise ValueError("--state-max-age must be greater than zero")
    if args.pose_timeout <= 0.0:
        raise ValueError("--pose-timeout must be greater than zero")
    # Keep CLI validation and runtime controller wiring on exactly the same
    # configuration path so a caller cannot silently reintroduce mismatched
    # stop/restart/acceptance semantics.
    build_final_pose_config(args, deadline=0.0).validate()


def main(
    argv: Optional[List[str]] = None,
    *,
    default_absolute_route: bool = True,
    description: Optional[str] = None,
) -> int:
    args = parse_args(
        argv,
        default_absolute_route=default_absolute_route,
        description=description,
    )
    try:
        validate_args(args)
        waypoint_file = args.waypoints.expanduser().resolve()
        waypoints, file_interface, source_payload = load_waypoints(waypoint_file)
        recorded_route = build_route(args, waypoints)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    interface = args.interface or file_interface or "eth0"
    output_dir = args.output.expanduser().resolve()

    print(f"Waypoint file: {waypoint_file}", flush=True)
    print("Recorded route from file:", flush=True)
    print_route(recorded_route)

    ChannelFactoryInitialize(0, interface)
    latest_state = LatestState()
    subscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    subscriber.Init(latest_state.update, 10)

    print(f"Waiting for rt/sportmodestate on {interface}...", flush=True)
    if not wait_for_state(latest_state, args.pose_timeout):
        print(f"error: no pose received within {args.pose_timeout:.1f} s", file=sys.stderr)
        return 1

    current = require_state(latest_state, args.state_max_age)
    route_anchor_state = current
    recorded_start_error = distance_xy(current, recorded_route[0])
    route = recorded_route if args.absolute_route else anchor_route_to_current_pose(recorded_route, current)
    route_yaw_offset = (
        0.0
        if args.absolute_route
        else wrap_angle(current.yaw_rad - recorded_route[0].yaw_rad)
    )
    start_error = distance_xy(current, route[0])
    initial_start_error = start_error
    initial_start_yaw_error = wrap_angle(route[0].yaw_rad - current.yaw_rad)
    print(
        f"Current pose: x={current.x_m:.3f}, y={current.y_m:.3f}, yaw={current.yaw_rad:.3f}; "
        f"distance to recorded route start={recorded_start_error:.3f} m",
        flush=True,
    )
    if args.absolute_route:
        print("Route mode: absolute odom targets.", flush=True)
    else:
        print(
            "Route mode: JSON-relative route aligned to the current start pose "
            f"(yaw offset={math.degrees(route_yaw_offset):.2f} deg). Runtime route:",
            flush=True,
        )
        print_route(route)

    # Unless explicitly skipped, always dock and verify stability at route[0]
    # before the fixed-frequency capture thread is created.
    needs_pre_nav = not args.skip_start_check
    if needs_pre_nav:
        print(
            f"Docking and stabilizing at route start before capture: distance={start_error:.3f} m, "
            f"yaw_error={math.degrees(initial_start_yaw_error):.2f} deg. Capture is not running yet.",
            flush=True,
        )
    else:
        print(
            f"warning: first-waypoint docking was skipped; capture will start at distance={start_error:.3f} m, "
            f"yaw_error={math.degrees(initial_start_yaw_error):.2f} deg from route start.",
            flush=True,
        )

    if args.dry_run:
        if needs_pre_nav:
            print("dry-run: would dock and stabilize at the first route waypoint before starting capture.", flush=True)
        print("dry-run: no motion command sent and no capture directory created.", flush=True)
        return 0

    try:
        require_motion_mode(args.mode)
    except Exception as exc:
        print(f"error: MCF mode verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    sport = SportClient()
    sport.SetTimeout(10.0)
    sport.Init()
    joystick_disabled = False
    try:
        code = sport.SwitchJoystick(False)
        if code != 0:
            raise RuntimeError(f"SwitchJoystick(False) failed; code={code}")
        joystick_disabled = True
        code = sport.BalanceStand()
        if code != 0:
            raise RuntimeError(f"BalanceStand failed; code={code}")
        code = sport.SpeedLevel(1)
        if code != 0:
            raise RuntimeError(f"SpeedLevel(1) failed; code={code}")
    except Exception as exc:
        stop_robot(sport)
        if joystick_disabled:
            try:
                sport.SwitchJoystick(True)
            except Exception:
                pass
        print(f"error: sport client setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if needs_pre_nav:
        pre_nav_collector = NoCaptureCollector()
        pre_nav_source = Waypoint(
            index=0,
            name="current_pose",
            x_m=current.x_m,
            y_m=current.y_m,
            z_m=current.z_m,
            yaw_rad=current.yaw_rad,
        )
        print(
            f"Pre-navigating to route start {route[0].index}:{route[0].name} with "
            f"position settle gate={args.position_tolerance + args.arrival_position_hysteresis:.3f} m, "
            f"coupled yaw stop={args.final_yaw_stop_deg:.1f} deg, "
            f"yaw outer ceiling={args.final_yaw_settle_deg:.1f} deg; "
            "capture is not running yet.",
            flush=True,
        )
        try:
            navigate_segment(sport, latest_state, pre_nav_collector, pre_nav_source, route[0], 0, args)
        except KeyboardInterrupt:
            print("\nInterrupted during pre-navigation; stopping robot.", flush=True)
            stop_robot(sport)
            try:
                sport.SwitchJoystick(True)
            except Exception:
                pass
            return 130
        except Exception as exc:
            stop_robot(sport)
            try:
                sport.SwitchJoystick(True)
            except Exception:
                pass
            print(f"error: pre-navigation to route start failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

        current = require_state(latest_state, args.state_max_age)
        start_error = distance_xy(current, route[0])
        start_yaw_error = wrap_angle(route[0].yaw_rad - current.yaw_rad)
        print(
            f"Route start is stable: distance={start_error:.3f} m, "
            f"yaw_error={math.degrees(start_yaw_error):.2f} deg. Starting continuous capture now.",
            flush=True,
        )
    else:
        start_yaw_error = initial_start_yaw_error

    try:
        output_dir.mkdir(parents=True, exist_ok=False)
        session_payload = {
            "schema": "go2_waypoint_nav_capture_v3",
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "interface": interface,
            "waypoint_file": str(waypoint_file),
            "source_schema": source_payload.get("schema"),
            "target_hz": args.hz,
            "continuous_capture_during_navigation": True,
            "navigation_controller": "coupled_se2_final_pose_controller_v12_episode_watchdog",
            "required_motion_mode": args.mode,
            "control_period": args.control_period,
            "return_reverse": args.return_reverse,
            "pair_nav": args.pair_nav,
            "route_mode": "absolute" if args.absolute_route else "relative",
            "route_alignment": None
            if args.absolute_route
            else {
                "method": "se2_recorded_start_to_runtime_start",
                "recorded_start": asdict(recorded_route[0]),
                "runtime_start_pose": asdict(
                    Waypoint(
                        index=recorded_route[0].index,
                        name=recorded_route[0].name,
                        x_m=route_anchor_state.x_m,
                        y_m=route_anchor_state.y_m,
                        z_m=route_anchor_state.z_m,
                        yaw_rad=route_anchor_state.yaw_rad,
                    )
                ),
                "yaw_offset_rad": route_yaw_offset,
            },
            "pre_nav_to_route_start": needs_pre_nav,
            "start_distance_before_pre_nav_m": initial_start_error,
            "start_distance_after_pre_nav_m": start_error,
            "start_yaw_error_before_pre_nav_rad": initial_start_yaw_error,
            "start_yaw_error_after_pre_nav_rad": start_yaw_error,
            "start_distance_to_recorded_route_start_m": recorded_start_error,
            "recorded_route": [asdict(waypoint) for waypoint in recorded_route],
            "route": [asdict(waypoint) for waypoint in route],
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        }
        (output_dir / "session.json").write_text(
            json.dumps(session_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        stop_robot(sport)
        try:
            sport.SwitchJoystick(True)
        except Exception:
            pass
        print(f"error: failed to create capture output: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    try:
        collector = DataCollector(output_dir, args.hz, latest_state)
        collector.start()
        collector.replace_status(default_status())
    except Exception as exc:
        stop_robot(sport)
        try:
            sport.SwitchJoystick(True)
        except Exception:
            pass
        print(f"error: failed to start continuous capture: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if not collector.wait_for_first_sample(5.0):
        stop_robot(sport)
        collector.stop()
        collector.close()
        try:
            sport.SwitchJoystick(True)
        except Exception:
            pass
        print("error: continuous capture did not produce its first sample within 5.0 s", file=sys.stderr)
        return 1
    collector.record_event("session_start", route[0], note=f"route_start={route[0].name}")

    exit_code = 0
    try:
        print(f"Starting navigation and capture. Output: {output_dir}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        for segment_id in range(1, len(route)):
            navigate_segment(sport, latest_state, collector, route[segment_id - 1], route[segment_id], segment_id, args)
        collector.record_event("session_complete", route[-1], note="all route segments completed")
        print("Navigation complete.", flush=True)
    except KeyboardInterrupt:
        stop_robot(sport)
        print("\nInterrupted; stopping robot.", flush=True)
        exit_code = 130
        collector.record_event("interrupted", None)
    except Exception as exc:
        # Stop before console/filesystem reporting: those operations may block
        # while the last MCF velocity command remains latched.
        stop_robot(sport)
        print(f"error: navigation failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        exit_code = 1
        collector.record_event("navigation_failed", None, note=f"{type(exc).__name__}: {exc}")
    finally:
        stop_robot(sport)
        collector.update_status(
            command_vx_mps=f"{0.0:.9f}",
            command_vy_mps=f"{0.0:.9f}",
            command_vyaw_radps=f"{0.0:.9f}",
        )
        collector.stop()
        collector.close()
        try:
            sport.SwitchJoystick(True)
        except Exception:
            pass
        print(f"Capture summary: {collector.summary()}", flush=True)
        print(f"Data: {output_dir}", flush=True)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
