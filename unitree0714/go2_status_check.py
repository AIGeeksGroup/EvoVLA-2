#!/usr/bin/env python3
"""Read-only Go2 status snapshot.

This tool does not send movement, stand, recovery, joystick, or mode-switch
commands. It only queries the motion switcher and subscribes to state topics.
"""

import argparse
import json
import math
import struct
import os
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from typing import Any, Dict, Optional


SDK_PATH = os.environ.get("UNITREE_SDK_ROOT")
if SDK_PATH and SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_


class LatestMessage:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._msg: Optional[Any] = None
        self._host_time: Optional[float] = None

    def update(self, msg: Any) -> None:
        with self._lock:
            self._msg = msg
            self._host_time = time.time()

    def get(self) -> tuple[Optional[Any], Optional[float]]:
        with self._lock:
            return self._msg, self._host_time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read current Go2 status and motion mode without commanding motion.")
    parser.add_argument("--interface", default="eth0", help="Network interface connected to Go2")
    parser.add_argument("--timeout", type=float, default=3.0, help="Seconds to wait for state messages")
    parser.add_argument("--watch", action="store_true", help="Refresh continuously")
    parser.add_argument("--interval", type=float, default=1.0, help="Refresh interval for --watch")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument("--sport-topic", default="rt/sportmodestate", help="Sport mode state topic")
    parser.add_argument("--lowstate-topic", default="rt/lowstate", help="Low state topic")
    parser.add_argument("--skip-lowstate", action="store_true", help="Do not subscribe to lowstate")
    parser.add_argument("--skip-motion-mode", action="store_true", help="Do not call MotionSwitcher.CheckMode()")
    parser.add_argument("--motor-count", type=int, default=12, help="Number of Go2 motors to summarize from lowstate")
    return parser.parse_args()


def wait_for_any(sport_state: LatestMessage, low_state: Optional[LatestMessage], timeout: float) -> None:
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        sport_msg, _ = sport_state.get()
        low_msg = None if low_state is None else low_state.get()[0]
        if sport_msg is not None and (low_state is None or low_msg is not None):
            return
        time.sleep(0.05)


def deg(rad: float) -> float:
    return math.degrees(float(rad))


def round_list(values: Any, digits: int = 3) -> list[float]:
    return [round(float(value), digits) for value in values]


def attitude_label(roll_deg: float, pitch_deg: float) -> str:
    max_tilt = max(abs(roll_deg), abs(pitch_deg))
    if max_tilt <= 25.0:
        return "upright"
    if max_tilt >= 120.0:
        return "possibly inverted"
    if max_tilt >= 55.0:
        return "fallen/sideways"
    return "tilted"


def query_motion_mode(timeout: float) -> Dict[str, Any]:
    try:
        switcher = MotionSwitcherClient()
        switcher.SetTimeout(timeout)
        switcher.Init()
        code, data = switcher.CheckMode()
        return {
            "ok": code == 0,
            "code": code,
            "name": data.get("name") if code == 0 and data else None,
            "form": data.get("form") if code == 0 and data else None,
            "raw": data,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def parse_remote(raw_remote: Any) -> Dict[str, Any]:
    data = bytes(int(value) & 0xFF for value in raw_remote)
    if len(data) < 24:
        return {"available": False, "length": len(data)}

    buttons1 = data[2]
    buttons2 = data[3]
    button_bits = {
        "R1": (buttons1 >> 0) & 1,
        "L1": (buttons1 >> 1) & 1,
        "Start": (buttons1 >> 2) & 1,
        "Select": (buttons1 >> 3) & 1,
        "R2": (buttons1 >> 4) & 1,
        "L2": (buttons1 >> 5) & 1,
        "F1": (buttons1 >> 6) & 1,
        "F3": (buttons1 >> 7) & 1,
        "A": (buttons2 >> 0) & 1,
        "B": (buttons2 >> 1) & 1,
        "X": (buttons2 >> 2) & 1,
        "Y": (buttons2 >> 3) & 1,
        "Up": (buttons2 >> 4) & 1,
        "Right": (buttons2 >> 5) & 1,
        "Down": (buttons2 >> 6) & 1,
        "Left": (buttons2 >> 7) & 1,
    }
    sticks = {
        "Lx": struct.unpack("<f", data[4:8])[0],
        "Rx": struct.unpack("<f", data[8:12])[0],
        "Ry": struct.unpack("<f", data[12:16])[0],
        "Ly": struct.unpack("<f", data[20:24])[0],
    }
    return {
        "available": True,
        "pressed": [name for name, pressed in button_bits.items() if pressed],
        "buttons": button_bits,
        "sticks": {name: round(float(value), 3) for name, value in sticks.items()},
    }


def sport_snapshot(msg: SportModeState_, host_time: Optional[float]) -> Dict[str, Any]:
    roll_deg = deg(msg.imu_state.rpy[0])
    pitch_deg = deg(msg.imu_state.rpy[1])
    yaw_deg = deg(msg.imu_state.rpy[2])
    return {
        "received_age_s": None if host_time is None else round(max(0.0, time.time() - host_time), 3),
        "stamp": {"sec": int(msg.stamp.sec), "nanosec": int(msg.stamp.nanosec)},
        "error_code": int(msg.error_code),
        "mode": int(msg.mode),
        "progress": round(float(msg.progress), 3),
        "gait_type": int(msg.gait_type),
        "attitude_deg": {
            "roll": round(roll_deg, 2),
            "pitch": round(pitch_deg, 2),
            "yaw": round(yaw_deg, 2),
            "label": attitude_label(roll_deg, pitch_deg),
        },
        "imu": {
            "gyro_radps": round_list(msg.imu_state.gyroscope),
            "accel_mps2": round_list(msg.imu_state.accelerometer),
            "temperature": int(msg.imu_state.temperature),
        },
        "position_m": round_list(msg.position),
        "body_height_m": round(float(msg.body_height), 3),
        "velocity_mps": round_list(msg.velocity),
        "yaw_speed_radps": round(float(msg.yaw_speed), 3),
        "foot_force": [int(value) for value in msg.foot_force],
        "range_obstacle_m": round_list(msg.range_obstacle),
    }


def lowstate_snapshot(msg: LowState_, host_time: Optional[float], motor_count: int) -> Dict[str, Any]:
    motors = list(msg.motor_state)[: max(0, motor_count)]
    temperatures = [int(motor.temperature) for motor in motors]
    lost_count = sum(1 for motor in motors if int(motor.lost) != 0)
    motor_modes = Counter(int(motor.mode) for motor in motors)
    motor_details = [
        {
            "index": index,
            "mode": int(motor.mode),
            "q_rad": round(float(motor.q), 4),
            "dq_radps": round(float(motor.dq), 4),
            "tau_est_nm": round(float(motor.tau_est), 4),
            "temperature": int(motor.temperature),
            "lost": int(motor.lost),
        }
        for index, motor in enumerate(motors)
    ]
    cell_voltages = [int(value) for value in msg.bms_state.cell_vol if int(value) > 0]
    roll_deg = deg(msg.imu_state.rpy[0])
    pitch_deg = deg(msg.imu_state.rpy[1])
    yaw_deg = deg(msg.imu_state.rpy[2])

    return {
        "received_age_s": None if host_time is None else round(max(0.0, time.time() - host_time), 3),
        "head": [int(value) for value in msg.head],
        "level_flag": int(msg.level_flag),
        "tick": int(msg.tick),
        "bit_flag": int(msg.bit_flag),
        "attitude_deg": {
            "roll": round(roll_deg, 2),
            "pitch": round(pitch_deg, 2),
            "yaw": round(yaw_deg, 2),
            "label": attitude_label(roll_deg, pitch_deg),
        },
        "imu": {
            "gyro_radps": round_list(msg.imu_state.gyroscope),
            "accel_mps2": round_list(msg.imu_state.accelerometer),
            "temperature": int(msg.imu_state.temperature),
        },
        "power": {
            "voltage_v": round(float(msg.power_v), 2),
            "current_a": round(float(msg.power_a), 2),
            "ntc1": int(msg.temperature_ntc1),
            "ntc2": int(msg.temperature_ntc2),
            "fan_frequency": [int(value) for value in msg.fan_frequency],
        },
        "bms": {
            "status": int(msg.bms_state.status),
            "soc_percent": int(msg.bms_state.soc),
            "current_raw": int(msg.bms_state.current),
            "cycle": int(msg.bms_state.cycle),
            "bq_ntc": [int(value) for value in msg.bms_state.bq_ntc],
            "mcu_ntc": [int(value) for value in msg.bms_state.mcu_ntc],
            "cell_min_raw": min(cell_voltages) if cell_voltages else None,
            "cell_max_raw": max(cell_voltages) if cell_voltages else None,
        },
        "foot_force": [int(value) for value in msg.foot_force],
        "foot_force_est": [int(value) for value in msg.foot_force_est],
        "motors": {
            "count": len(motors),
            "mode_counts": dict(sorted(motor_modes.items())),
            "lost_count": lost_count,
            "temperature_min": min(temperatures) if temperatures else None,
            "temperature_max": max(temperatures) if temperatures else None,
            "lost_indices": [motor["index"] for motor in motor_details if motor["lost"] != 0],
            "details": motor_details,
        },
        "remote": parse_remote(msg.wireless_remote),
    }


def build_status(args: argparse.Namespace, sport_state: LatestMessage, low_state: Optional[LatestMessage]) -> Dict[str, Any]:
    sport_msg, sport_time = sport_state.get()
    low_msg, low_time = (None, None) if low_state is None else low_state.get()

    status: Dict[str, Any] = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "interface": args.interface,
        "motion_mode": None if args.skip_motion_mode else query_motion_mode(args.timeout),
        "sport_state": None if sport_msg is None else sport_snapshot(sport_msg, sport_time),
        "low_state": None if low_msg is None else lowstate_snapshot(low_msg, low_time, args.motor_count),
    }

    attitude = None
    if status["sport_state"] is not None:
        attitude = status["sport_state"]["attitude_deg"]
    elif status["low_state"] is not None:
        attitude = status["low_state"]["attitude_deg"]

    status["safety"] = {
        "attitude_label": None if attitude is None else attitude["label"],
        "not_upright": False if attitude is None else attitude["label"] != "upright",
    }
    return status


def print_section(title: str) -> None:
    print(f"\n== {title} ==")


def print_human(status: Dict[str, Any]) -> None:
    print(f"Go2 status at {status['time']}  interface={status['interface']}")

    print_section("Motion switcher")
    motion = status.get("motion_mode")
    if motion is None:
        print("skipped")
    elif motion.get("ok"):
        print(f"code={motion.get('code')} name={motion.get('name')} form={motion.get('form')} raw={motion.get('raw')}")
    else:
        print(f"unavailable: {motion.get('error', 'code=' + str(motion.get('code')))}")

    print_section("Sport state")
    sport = status.get("sport_state")
    if sport is None:
        print("no message received")
    else:
        att = sport["attitude_deg"]
        print(
            f"age={sport['received_age_s']}s error_code={sport['error_code']} "
            f"mode={sport['mode']} gait={sport['gait_type']} progress={sport['progress']}"
        )
        print(
            f"attitude: roll={att['roll']} deg pitch={att['pitch']} deg "
            f"yaw={att['yaw']} deg label={att['label']}"
        )
        print(
            f"position_m={sport['position_m']} body_height_m={sport['body_height_m']} "
            f"velocity_mps={sport['velocity_mps']} yaw_speed_radps={sport['yaw_speed_radps']}"
        )
        print(f"foot_force={sport['foot_force']} range_obstacle_m={sport['range_obstacle_m']}")
        print(f"imu: gyro_radps={sport['imu']['gyro_radps']} accel_mps2={sport['imu']['accel_mps2']}")

    print_section("Low state")
    low = status.get("low_state")
    if low is None:
        print("no message received")
    else:
        att = low["attitude_deg"]
        print(f"age={low['received_age_s']}s level_flag={low['level_flag']} tick={low['tick']} bit_flag={low['bit_flag']}")
        print(
            f"attitude: roll={att['roll']} deg pitch={att['pitch']} deg "
            f"yaw={att['yaw']} deg label={att['label']}"
        )
        print(
            f"power: {low['power']['voltage_v']} V, {low['power']['current_a']} A, "
            f"ntc=({low['power']['ntc1']}, {low['power']['ntc2']}), fan={low['power']['fan_frequency']}"
        )
        print(
            f"bms: soc={low['bms']['soc_percent']}% status={low['bms']['status']} "
            f"cycle={low['bms']['cycle']} current_raw={low['bms']['current_raw']} "
            f"cell_raw_min/max={low['bms']['cell_min_raw']}/{low['bms']['cell_max_raw']}"
        )
        print(f"foot_force={low['foot_force']} foot_force_est={low['foot_force_est']}")
        print(
            f"motors: count={low['motors']['count']} modes={low['motors']['mode_counts']} "
            f"lost={low['motors']['lost_count']} temp_min/max="
            f"{low['motors']['temperature_min']}/{low['motors']['temperature_max']}"
        )
        if low["motors"]["lost_indices"]:
            print(f"motor lost indices: {low['motors']['lost_indices']}")
        hot_or_lost = [
            motor
            for motor in low["motors"]["details"]
            if motor["lost"] != 0 or motor["temperature"] >= 65 or abs(motor["tau_est_nm"]) >= 3.0
        ]
        if hot_or_lost:
            compact = [
                {
                    "i": motor["index"],
                    "mode": motor["mode"],
                    "temp": motor["temperature"],
                    "tau": motor["tau_est_nm"],
                    "lost": motor["lost"],
                }
                for motor in hot_or_lost
            ]
            print(f"motor alerts: {compact}")
        remote = low["remote"]
        if remote.get("available"):
            print(f"remote: pressed={remote['pressed']} sticks={remote['sticks']}")
        else:
            print(f"remote: unavailable length={remote.get('length')}")

    safety = status["safety"]
    print_section("Safety")
    if safety["not_upright"]:
        print(
            "NOT UPRIGHT: do not run navigation, Move, BalanceStand, or RecoveryStand blindly. "
            "Stop external clients first. If the robot is physically upside down, the safest path is "
            "to power/torque it down according to your lab procedure, manually place it upright, then restart."
        )
    else:
        print("upright according to current roll/pitch threshold")


def main() -> int:
    args = parse_args()
    if args.timeout < 0:
        print("error: --timeout must be >= 0", file=sys.stderr)
        return 2
    if args.interval <= 0:
        print("error: --interval must be > 0", file=sys.stderr)
        return 2
    if args.motor_count < 0:
        print("error: --motor-count must be >= 0", file=sys.stderr)
        return 2

    ChannelFactoryInitialize(0, args.interface)

    sport_state = LatestMessage()
    sport_subscriber = ChannelSubscriber(args.sport_topic, SportModeState_)
    sport_subscriber.Init(sport_state.update, 10)

    low_state = None
    if not args.skip_lowstate:
        low_state = LatestMessage()
        low_subscriber = ChannelSubscriber(args.lowstate_topic, LowState_)
        low_subscriber.Init(low_state.update, 10)

    wait_for_any(sport_state, low_state, args.timeout)

    while True:
        status = build_status(args, sport_state, low_state)
        if args.json:
            print(json.dumps(status, ensure_ascii=False, indent=2))
        else:
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print_human(status)
        if not args.watch:
            break
        time.sleep(args.interval)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
