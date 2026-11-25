"""Pure final-pose controller state machine for Go2 waypoint navigation.

This module intentionally has no Unitree SDK, DDS, ROS, sleep, or wall-clock
dependencies.  The caller supplies observations and a monotonic timestamp;
the controller returns a bounded velocity command and an explicit state.  It
can therefore be regression-tested without connecting to a robot.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple


MODE_CORRECT = "correct"
MODE_BRAKE = "brake"
MODE_HOLD = "hold"

STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_STUCK = "stuck"
STATUS_SETTLE_FAILED = "settle_failed"
STATUS_DEADLINE = "deadline"
STATUS_UNSAFE = "unsafe"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _slew_toward(current: float, target: float, max_delta: float) -> float:
    if target > current:
        return min(target, current + max_delta)
    return max(target, current - max_delta)


@dataclass(frozen=True)
class FinalPoseConfig:
    position_stop_m: float
    position_restart_m: float
    yaw_stop_rad: float
    yaw_restart_rad: float
    stable_duration_s: float
    settle_timeout_s: float
    stable_linear_speed_mps: float
    stable_yaw_speed_radps: float
    min_stable_samples: int
    max_stable_sample_gap_s: float
    min_translation_speed_mps: float
    max_translation_speed_mps: float
    max_yaw_speed_radps: float
    min_yaw_speed_radps: float
    distance_kp: float
    yaw_kp: float
    yaw_kd: float
    linear_accel_limit_mps2: float
    linear_brake_accel_limit_mps2: float
    yaw_accel_limit_radps2: float
    control_period_s: float
    yaw_response_timeout_s: float
    yaw_boost_step_radps: float
    stuck_timeout_s: float
    position_progress_epsilon_m: float
    yaw_progress_epsilon_rad: float
    max_correction_distance_m: float
    deadline_s: float
    filter_alpha: float = 0.2

    def validate(self) -> None:
        numeric_values = (
            self.position_stop_m,
            self.position_restart_m,
            self.yaw_stop_rad,
            self.yaw_restart_rad,
            self.stable_duration_s,
            self.settle_timeout_s,
            self.stable_linear_speed_mps,
            self.stable_yaw_speed_radps,
            self.max_stable_sample_gap_s,
            self.min_translation_speed_mps,
            self.max_translation_speed_mps,
            self.max_yaw_speed_radps,
            self.min_yaw_speed_radps,
            self.distance_kp,
            self.yaw_kp,
            self.yaw_kd,
            self.linear_accel_limit_mps2,
            self.linear_brake_accel_limit_mps2,
            self.yaw_accel_limit_radps2,
            self.control_period_s,
            self.yaw_response_timeout_s,
            self.yaw_boost_step_radps,
            self.stuck_timeout_s,
            self.position_progress_epsilon_m,
            self.yaw_progress_epsilon_rad,
            self.max_correction_distance_m,
            self.deadline_s,
            self.filter_alpha,
        )
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError("final pose configuration values must be finite")
        if not 0.0 < self.position_stop_m < self.position_restart_m:
            raise ValueError("final position stop/restart gates are invalid")
        if not 0.0 < self.yaw_stop_rad < self.yaw_restart_rad:
            raise ValueError("final yaw stop/restart gates are invalid")
        if self.stable_duration_s < 0.0 or self.settle_timeout_s <= 0.0:
            raise ValueError("final stability durations are invalid")
        if self.stable_linear_speed_mps < 0.0 or self.stable_yaw_speed_radps < 0.0:
            raise ValueError("final stable-speed gates are invalid")
        if self.min_stable_samples < 2:
            raise ValueError("at least two fresh samples are required for stable arrival")
        if self.max_stable_sample_gap_s <= 0.0:
            raise ValueError("maximum stable sample gap must be positive")
        if not 0.0 < self.min_translation_speed_mps <= self.max_translation_speed_mps:
            raise ValueError("final translation speed limits are invalid")
        if not 0.0 <= self.min_yaw_speed_radps <= self.max_yaw_speed_radps:
            raise ValueError("final yaw speed limits are invalid")
        if self.distance_kp <= 0.0 or self.yaw_kp <= 0.0 or self.yaw_kd < 0.0:
            raise ValueError("final pose gains are invalid")
        if (
            self.linear_accel_limit_mps2 <= 0.0
            or self.linear_brake_accel_limit_mps2 <= 0.0
            or self.yaw_accel_limit_radps2 <= 0.0
        ):
            raise ValueError("final pose acceleration limits are invalid")
        if self.control_period_s <= 0.0 or self.yaw_response_timeout_s <= 0.0:
            raise ValueError("final pose timing values are invalid")
        if self.yaw_boost_step_radps <= 0.0:
            raise ValueError("final yaw boost step must be positive")
        if self.stuck_timeout_s < 0.0:
            raise ValueError("final stuck timeout cannot be negative")
        if self.position_progress_epsilon_m <= 0.0 or self.yaw_progress_epsilon_rad <= 0.0:
            raise ValueError("final progress epsilons must be positive")
        if self.max_correction_distance_m <= self.position_restart_m:
            raise ValueError("final correction radius must exceed the position restart gate")
        if not math.isfinite(self.deadline_s):
            raise ValueError("final pose deadline must be finite")
        if not 0.0 < self.filter_alpha <= 1.0:
            raise ValueError("final pose filter alpha must be in (0, 1]")


@dataclass(frozen=True)
class FinalPoseObservation:
    sample_id: int
    distance_m: float
    error_forward_m: float
    error_left_m: float
    yaw_error_rad: float
    planar_speed_mps: float
    yaw_speed_radps: float

    def is_finite(self) -> bool:
        return all(
            math.isfinite(value)
            for value in (
                self.distance_m,
                self.error_forward_m,
                self.error_left_m,
                self.yaw_error_rad,
                self.planar_speed_mps,
                self.yaw_speed_radps,
            )
        )


@dataclass(frozen=True)
class FinalPoseDecision:
    vx_mps: float
    vy_mps: float
    vyaw_radps: float
    status: str
    phase: str
    reason: str
    position_mode: str
    yaw_mode: str
    stable_elapsed_s: float
    stable_sample_count: int
    adaptive_min_yaw_speed_radps: float
    fresh_sample: bool
    events: Tuple[str, ...]


class FinalPoseController:
    """Stateful, deterministic SE(2) final-pose controller."""

    def __init__(self, config: FinalPoseConfig) -> None:
        config.validate()
        self.config = config
        self.initialized = False
        self.terminal_status: Optional[str] = None
        self.terminal_reason = ""

        self.position_mode = MODE_BRAKE
        self.yaw_mode = MODE_BRAKE
        self.command_vx = 0.0
        self.command_vy = 0.0
        self.command_vyaw = 0.0
        self.adaptive_min_yaw_speed = min(
            config.min_yaw_speed_radps,
            config.max_yaw_speed_radps,
        )

        self.last_sample_id: Optional[int] = None
        self.last_fresh_sample_at: Optional[float] = None
        self.filtered_distance = 0.0
        self.filtered_abs_yaw_error = 0.0
        self.filtered_planar_speed = 0.0
        self.filtered_abs_yaw_speed = 0.0

        self.stable_since: Optional[float] = None
        self.stable_sample_count = 0
        self.settling_since: Optional[float] = None
        self.no_response_since: Optional[float] = None
        self.position_correction_started_at: Optional[float] = None
        self.yaw_correction_started_at: Optional[float] = None
        self.position_progress_filter = 0.0
        self.yaw_progress_filter = 0.0
        self.position_progress_anchor = math.inf
        self.yaw_progress_anchor = math.inf
        self.position_progress_active = False
        self.yaw_progress_active = False
        self.position_progress_seen = False
        self.yaw_progress_seen = False
        self.position_progress_paused_at: Optional[float] = None
        self.yaw_progress_paused_at: Optional[float] = None
        self.position_progress_episode = 0
        self.yaw_progress_episode = 0
        self.yaw_brake_away_sample_count = 0

        # Global best values are diagnostics only.  Watchdog progress is
        # measured from the episode-local anchors above, because a BRAKE
        # rebound must not force a restarted correction to beat the pose from
        # before the rebound.
        self.best_distance = math.inf
        self.best_abs_yaw_error = math.inf
        self.global_position_progress_anchor = math.inf
        self.global_yaw_progress_anchor = math.inf
        self.last_position_progress_at = 0.0
        self.last_yaw_progress_at = 0.0
        self.last_global_position_progress_at = 0.0
        self.last_global_yaw_progress_at = 0.0

    def _initialize(self, observation: FinalPoseObservation, now_s: float) -> None:
        self.position_mode = (
            MODE_CORRECT
            if observation.distance_m > self.config.position_stop_m
            else MODE_BRAKE
        )
        self.yaw_mode = (
            MODE_CORRECT
            if abs(observation.yaw_error_rad) > self.config.yaw_stop_rad
            else MODE_BRAKE
        )
        self.filtered_distance = observation.distance_m
        self.filtered_abs_yaw_error = abs(observation.yaw_error_rad)
        self.filtered_planar_speed = observation.planar_speed_mps
        self.filtered_abs_yaw_speed = abs(observation.yaw_speed_radps)
        self.last_sample_id = observation.sample_id
        self.last_fresh_sample_at = now_s
        self.best_distance = observation.distance_m
        self.best_abs_yaw_error = abs(observation.yaw_error_rad)
        self.global_position_progress_anchor = observation.distance_m
        self.global_yaw_progress_anchor = abs(observation.yaw_error_rad)
        self.position_progress_filter = observation.distance_m
        self.yaw_progress_filter = abs(observation.yaw_error_rad)
        self.position_progress_anchor = observation.distance_m
        self.yaw_progress_anchor = abs(observation.yaw_error_rad)
        self.position_progress_active = self.position_mode == MODE_CORRECT
        self.yaw_progress_active = self.yaw_mode == MODE_CORRECT
        self.position_progress_seen = False
        self.yaw_progress_seen = False
        self.position_progress_paused_at = (
            None if self.position_progress_active else now_s
        )
        self.yaw_progress_paused_at = None if self.yaw_progress_active else now_s
        self.position_progress_episode = int(self.position_progress_active)
        self.yaw_progress_episode = int(self.yaw_progress_active)
        self.last_position_progress_at = now_s
        self.last_yaw_progress_at = now_s
        self.last_global_position_progress_at = now_s
        self.last_global_yaw_progress_at = now_s
        if self.position_mode == MODE_CORRECT:
            self.position_correction_started_at = now_s
        if self.yaw_mode == MODE_CORRECT:
            self.yaw_correction_started_at = now_s
        self.initialized = True

    @staticmethod
    def _progress_age(now_s: float, last_progress_at: float, paused_at: Optional[float]) -> float:
        """Return correction-active no-progress age, excluding BRAKE/HOLD time."""

        effective_now = paused_at if paused_at is not None else now_s
        return max(0.0, effective_now - last_progress_at)

    def position_progress_age(self, now_s: float) -> float:
        return self._progress_age(
            now_s,
            self.last_position_progress_at,
            self.position_progress_paused_at,
        )

    def yaw_progress_age(self, now_s: float) -> float:
        return self._progress_age(
            now_s,
            self.last_yaw_progress_at,
            self.yaw_progress_paused_at,
        )

    def global_position_progress_age(self, now_s: float) -> float:
        return self._progress_age(
            now_s,
            self.last_global_position_progress_at,
            self.position_progress_paused_at,
        )

    def global_yaw_progress_age(self, now_s: float) -> float:
        return self._progress_age(
            now_s,
            self.last_global_yaw_progress_at,
            self.yaw_progress_paused_at,
        )

    def _terminal_decision(self, status: str, reason: str, fresh_sample: bool) -> FinalPoseDecision:
        self.terminal_status = status
        self.terminal_reason = reason
        self.command_vx = 0.0
        self.command_vy = 0.0
        self.command_vyaw = 0.0
        return self._decision(
            status=status,
            phase="final_pose_" + status,
            reason=reason,
            fresh_sample=fresh_sample,
            events=(),
        )

    def _decision(
        self,
        status: str,
        phase: str,
        reason: str,
        fresh_sample: bool,
        events: Tuple[str, ...],
    ) -> FinalPoseDecision:
        stable_elapsed = 0.0
        return FinalPoseDecision(
            vx_mps=self.command_vx,
            vy_mps=self.command_vy,
            vyaw_radps=self.command_vyaw,
            status=status,
            phase=phase,
            reason=reason,
            position_mode=self.position_mode,
            yaw_mode=self.yaw_mode,
            stable_elapsed_s=stable_elapsed,
            stable_sample_count=self.stable_sample_count,
            adaptive_min_yaw_speed_radps=self.adaptive_min_yaw_speed,
            fresh_sample=fresh_sample,
            events=events,
        )

    def step(
        self,
        observation: FinalPoseObservation,
        now_s: float,
    ) -> FinalPoseDecision:
        if self.terminal_status is not None:
            return self._terminal_decision(self.terminal_status, self.terminal_reason, False)

        # The segment deadline is absolute and has priority over a late success
        # sample.  Restarts, progress, and response-floor boosts never extend it.
        if now_s >= self.config.deadline_s:
            return self._terminal_decision(STATUS_DEADLINE, "absolute_deadline", False)

        if not observation.is_finite():
            return self._terminal_decision(STATUS_UNSAFE, "nonfinite_state", False)
        if observation.distance_m < 0.0 or observation.planar_speed_mps < 0.0:
            return self._terminal_decision(STATUS_UNSAFE, "invalid_state_magnitude", False)
        if observation.distance_m > self.config.max_correction_distance_m:
            return self._terminal_decision(STATUS_UNSAFE, "position_error_outside_correction_radius", False)

        fresh_sample = self.last_sample_id != observation.sample_id
        stable_sample_gap_exceeded = False
        if not self.initialized:
            self._initialize(observation, now_s)
            fresh_sample = True
        elif fresh_sample:
            if self.last_fresh_sample_at is not None:
                stable_sample_gap_exceeded = (
                    now_s - self.last_fresh_sample_at
                    > self.config.max_stable_sample_gap_s
                )
            alpha = self.config.filter_alpha
            self.filtered_distance += alpha * (observation.distance_m - self.filtered_distance)
            self.filtered_abs_yaw_error += alpha * (
                abs(observation.yaw_error_rad) - self.filtered_abs_yaw_error
            )
            self.filtered_planar_speed += alpha * (
                observation.planar_speed_mps - self.filtered_planar_speed
            )
            self.filtered_abs_yaw_speed += alpha * (
                abs(observation.yaw_speed_radps) - self.filtered_abs_yaw_speed
            )
            self.last_sample_id = observation.sample_id
            self.last_fresh_sample_at = now_s
        elif self.last_fresh_sample_at is not None:
            stable_sample_gap_exceeded = (
                now_s - self.last_fresh_sample_at
                > self.config.max_stable_sample_gap_s
            )

        # Host callbacks can remain recent while DDS replays the same robot
        # timestamp.  Never retain a non-zero command against such a frozen
        # physical observation.  A genuinely new sample after a long control
        # interval is allowed below, but it cannot contribute to stability.
        if not fresh_sample and stable_sample_gap_exceeded:
            return self._terminal_decision(
                STATUS_UNSAFE,
                "stale_robot_state_sample",
                False,
            )

        events = []

        # Raw errors drive hysteresis so a real rebound is not hidden by EMA.
        if self.position_mode == MODE_CORRECT:
            if observation.distance_m <= self.config.position_stop_m:
                self.position_mode = MODE_BRAKE
                events.append("position_correct_to_brake")
        elif self.position_mode == MODE_BRAKE:
            if observation.distance_m > self.config.position_restart_m:
                self.position_mode = MODE_CORRECT
                events.append("position_restart_outer_gate")
        elif observation.distance_m > self.config.position_restart_m:
            self.position_mode = MODE_CORRECT
            events.append("position_restart_outer_gate")
        elif observation.planar_speed_mps > self.config.stable_linear_speed_mps:
            self.position_mode = MODE_BRAKE
            events.append("position_hold_to_brake_speed")

        abs_yaw_error = abs(observation.yaw_error_rad)
        yaw_moving_away = observation.yaw_speed_radps * observation.yaw_error_rad < 0.0
        yaw_away_speed_is_measurable = (
            abs(observation.yaw_speed_radps)
            > self.config.stable_yaw_speed_radps
        )
        if self.yaw_mode == MODE_CORRECT:
            self.yaw_brake_away_sample_count = 0
            if abs_yaw_error <= self.config.yaw_stop_rad:
                self.yaw_mode = MODE_BRAKE
                events.append("yaw_correct_to_brake")
        elif self.yaw_mode == MODE_BRAKE:
            if fresh_sample and yaw_moving_away and yaw_away_speed_is_measurable:
                self.yaw_brake_away_sample_count += 1
            elif fresh_sample:
                self.yaw_brake_away_sample_count = 0
            if abs_yaw_error > self.config.yaw_restart_rad:
                self.yaw_mode = MODE_CORRECT
                self.yaw_brake_away_sample_count = 0
                events.append("yaw_restart_outer_gate")
            else:
                early_restart_gate = self.config.yaw_stop_rad + 0.25 * (
                    self.config.yaw_restart_rad - self.config.yaw_stop_rad
                )
                if (
                    fresh_sample
                    and abs_yaw_error > early_restart_gate
                    and yaw_moving_away
                    and yaw_away_speed_is_measurable
                    and self.yaw_brake_away_sample_count >= 2
                ):
                    self.yaw_mode = MODE_CORRECT
                    self.yaw_brake_away_sample_count = 0
                    events.append("yaw_brake_moving_away_restart")
        elif abs_yaw_error > self.config.yaw_restart_rad:
            self.yaw_mode = MODE_CORRECT
            self.yaw_brake_away_sample_count = 0
            events.append("yaw_restart_outer_gate")
        elif abs(observation.yaw_speed_radps) > self.config.stable_yaw_speed_radps:
            self.yaw_mode = MODE_BRAKE
            events.append("yaw_hold_to_brake_speed")

        # Learn the current MCF static yaw floor only from fresh, genuinely
        # stationary observations.  Never replace a reverse braking request
        # with a floor command in the target direction.
        if fresh_sample and self.yaw_mode == MODE_CORRECT:
            commanded_at_floor = abs(self.command_vyaw) >= max(
                0.01,
                self.adaptive_min_yaw_speed * 0.9,
            )
            command_toward_target = self.command_vyaw * observation.yaw_error_rad > 0.0
            no_measured_response = (
                abs(observation.yaw_speed_radps) <= self.config.stable_yaw_speed_radps
            )
            if (
                abs_yaw_error > self.config.yaw_stop_rad
                and commanded_at_floor
                and command_toward_target
                and no_measured_response
            ):
                if self.no_response_since is None:
                    self.no_response_since = now_s
                elif now_s - self.no_response_since >= self.config.yaw_response_timeout_s:
                    previous_floor = self.adaptive_min_yaw_speed
                    self.adaptive_min_yaw_speed = min(
                        self.config.max_yaw_speed_radps,
                        self.adaptive_min_yaw_speed + self.config.yaw_boost_step_radps,
                    )
                    self.no_response_since = now_s
                    if self.adaptive_min_yaw_speed > previous_floor + 1e-9:
                        # A real floor increase is a bounded recovery action,
                        # so give the newly commanded level one watchdog
                        # interval to produce motion. Once the maximum floor
                        # is reached, further waiting cannot refresh progress.
                        self.last_yaw_progress_at = now_s
                        self.last_global_yaw_progress_at = now_s
                        self.yaw_progress_anchor = self.yaw_progress_filter
                        events.append(
                            "yaw_floor_boost:{:.3f}->{:.3f}".format(
                                previous_floor,
                                self.adaptive_min_yaw_speed,
                            )
                        )
            else:
                self.no_response_since = None
        elif self.yaw_mode != MODE_CORRECT:
            self.no_response_since = None

        desired_vx = 0.0
        desired_vy = 0.0
        if self.position_mode == MODE_CORRECT:
            raw_vx = self.config.distance_kp * observation.error_forward_m
            raw_vy = self.config.distance_kp * observation.error_left_m
            peak = max(abs(raw_vx), abs(raw_vy))
            if peak > 1e-12:
                target_peak = _clamp(
                    peak,
                    self.config.min_translation_speed_mps,
                    self.config.max_translation_speed_mps,
                )
                scale = target_peak / peak
                desired_vx = raw_vx * scale
                desired_vy = raw_vy * scale

        desired_vyaw = 0.0
        if self.yaw_mode == MODE_CORRECT:
            desired_vyaw = _clamp(
                self.config.yaw_kp * observation.yaw_error_rad
                - self.config.yaw_kd * observation.yaw_speed_radps,
                -self.config.max_yaw_speed_radps,
                self.config.max_yaw_speed_radps,
            )
            if (
                abs(desired_vyaw) < self.adaptive_min_yaw_speed
                and (
                    abs(observation.yaw_speed_radps)
                    <= self.config.stable_yaw_speed_radps
                    or yaw_moving_away
                )
                and abs_yaw_error > self.config.yaw_stop_rad
                and desired_vyaw * observation.yaw_error_rad > 0.0
            ):
                desired_vyaw = math.copysign(
                    self.adaptive_min_yaw_speed,
                    observation.yaw_error_rad,
                )
        elif self.yaw_mode == MODE_BRAKE:
            # BRAKE is deliberately floor-free.  It may oppose measured
            # rotation, but it must never propel the existing rotation.
            if abs(observation.yaw_speed_radps) > self.config.stable_yaw_speed_radps:
                desired_vyaw = _clamp(
                    -self.config.yaw_kd * observation.yaw_speed_radps,
                    -self.config.max_yaw_speed_radps,
                    self.config.max_yaw_speed_radps,
                )

        linear_limit = (
            self.config.linear_brake_accel_limit_mps2
            if self.position_mode == MODE_BRAKE
            else self.config.linear_accel_limit_mps2
        )
        linear_delta = linear_limit * self.config.control_period_s
        yaw_delta = self.config.yaw_accel_limit_radps2 * self.config.control_period_s
        self.command_vx = _slew_toward(self.command_vx, desired_vx, linear_delta)
        self.command_vy = _slew_toward(self.command_vy, desired_vy, linear_delta)
        self.command_vyaw = _slew_toward(self.command_vyaw, desired_vyaw, yaw_delta)
        if (
            self.yaw_mode == MODE_BRAKE
            and abs(observation.yaw_speed_radps)
            > self.config.stable_yaw_speed_radps
            and self.command_vyaw * observation.yaw_speed_radps > 0.0
        ):
            # A CORRECT command can otherwise spend several slew-limited
            # cycles continuing to propel the measured rotation after BRAKE
            # begins.  Remove that unsafe tail immediately; subsequent cycles
            # build the derivative braking command through the normal limiter.
            self.command_vyaw = 0.0
            events.append("yaw_brake_propelling_tail_zeroed")
        commands_zero = (
            abs(self.command_vx) <= 1e-9
            and abs(self.command_vy) <= 1e-9
            and abs(self.command_vyaw) <= 1e-9
        )

        # BRAKE must finish inside the inner gate.  Stopping in the hysteresis
        # band does not permanently latch an imprecise pose.
        if (
            self.position_mode == MODE_BRAKE
            and abs(self.command_vx) <= 1e-9
            and abs(self.command_vy) <= 1e-9
            and max(observation.planar_speed_mps, self.filtered_planar_speed)
            <= self.config.stable_linear_speed_mps
        ):
            if observation.distance_m <= self.config.position_stop_m:
                self.position_mode = MODE_HOLD
                events.append("position_brake_to_hold")
            else:
                self.position_mode = MODE_CORRECT
                events.append("position_brake_to_correct")

        if (
            self.yaw_mode == MODE_BRAKE
            and abs(self.command_vyaw) <= 1e-9
            and max(abs(observation.yaw_speed_radps), self.filtered_abs_yaw_speed)
            <= self.config.stable_yaw_speed_radps
        ):
            if abs_yaw_error <= self.config.yaw_stop_rad:
                self.yaw_mode = MODE_HOLD
                events.append("yaw_brake_to_hold")
            else:
                self.yaw_mode = MODE_CORRECT
                events.append("yaw_brake_to_correct")

        # Keep watchdog filtering separate from the stability EMA.  Each axis
        # only consumes fresh observations while it is actively correcting.
        # Entering a new CORRECT episode rebases its filter/anchor at the
        # rebound pose, but deliberately does not refresh last_progress_at;
        # mode oscillation alone therefore cannot keep the controller alive.
        if self.position_mode == MODE_CORRECT:
            if not self.position_progress_active:
                if (
                    self.position_progress_paused_at is not None
                    and self.position_correction_started_at is not None
                ):
                    paused_duration = max(
                        0.0,
                        now_s - self.position_progress_paused_at,
                    )
                    self.last_position_progress_at += paused_duration
                    self.last_global_position_progress_at += paused_duration
                    self.position_correction_started_at += paused_duration
                self.position_progress_paused_at = None
                self.position_progress_active = True
                self.position_progress_seen = False
                self.position_progress_episode += 1
                self.position_progress_filter = observation.distance_m
                self.position_progress_anchor = observation.distance_m
            elif fresh_sample:
                if (
                    not self.position_progress_seen
                    and observation.distance_m > self.position_progress_filter
                ):
                    # Before the first accepted improvement, follow residual
                    # outward inertia to the episode's worst rebound pose.
                    # This rebase does not refresh the watchdog.
                    self.position_progress_filter = observation.distance_m
                    self.position_progress_anchor = observation.distance_m
                else:
                    alpha = self.config.filter_alpha
                    self.position_progress_filter += alpha * (
                        observation.distance_m - self.position_progress_filter
                    )
                if self.position_progress_filter < (
                    self.position_progress_anchor
                    - self.config.position_progress_epsilon_m
                ):
                    self.position_progress_anchor = self.position_progress_filter
                    self.last_position_progress_at = now_s
                    self.position_progress_seen = True
        else:
            if self.position_progress_active:
                self.position_progress_paused_at = now_s
            self.position_progress_active = False

        if self.yaw_mode == MODE_CORRECT:
            if not self.yaw_progress_active:
                if (
                    self.yaw_progress_paused_at is not None
                    and self.yaw_correction_started_at is not None
                ):
                    paused_duration = max(
                        0.0,
                        now_s - self.yaw_progress_paused_at,
                    )
                    self.last_yaw_progress_at += paused_duration
                    self.last_global_yaw_progress_at += paused_duration
                    self.yaw_correction_started_at += paused_duration
                self.yaw_progress_paused_at = None
                self.yaw_progress_active = True
                self.yaw_progress_seen = False
                self.yaw_progress_episode += 1
                self.yaw_progress_filter = abs_yaw_error
                self.yaw_progress_anchor = abs_yaw_error
            elif fresh_sample:
                if (
                    not self.yaw_progress_seen
                    and abs_yaw_error > self.yaw_progress_filter
                ):
                    self.yaw_progress_filter = abs_yaw_error
                    self.yaw_progress_anchor = abs_yaw_error
                else:
                    alpha = self.config.filter_alpha
                    self.yaw_progress_filter += alpha * (
                        abs_yaw_error - self.yaw_progress_filter
                    )
                if self.yaw_progress_filter < (
                    self.yaw_progress_anchor
                    - self.config.yaw_progress_epsilon_rad
                ):
                    self.yaw_progress_anchor = self.yaw_progress_filter
                    self.last_yaw_progress_at = now_s
                    self.yaw_progress_seen = True
        else:
            if self.yaw_progress_active:
                self.yaw_progress_paused_at = now_s
            self.yaw_progress_active = False

        if fresh_sample:
            self.best_distance = min(self.best_distance, self.filtered_distance)
            self.best_abs_yaw_error = min(
                self.best_abs_yaw_error,
                self.filtered_abs_yaw_error,
            )
            if (
                self.position_mode == MODE_CORRECT
                and self.filtered_distance
                < self.global_position_progress_anchor
                - self.config.position_progress_epsilon_m
            ):
                self.global_position_progress_anchor = self.filtered_distance
                self.last_global_position_progress_at = now_s
            if (
                self.yaw_mode == MODE_CORRECT
                and self.filtered_abs_yaw_error
                < self.global_yaw_progress_anchor
                - self.config.yaw_progress_epsilon_rad
            ):
                self.global_yaw_progress_anchor = self.filtered_abs_yaw_error
                self.last_global_yaw_progress_at = now_s

        is_correcting = self.position_mode == MODE_CORRECT or self.yaw_mode == MODE_CORRECT
        if is_correcting:
            self.settling_since = None
        else:
            if self.settling_since is None:
                self.settling_since = now_s

        if self.position_mode == MODE_CORRECT and self.position_correction_started_at is None:
            self.position_correction_started_at = now_s
            self.last_position_progress_at = now_s
            self.last_global_position_progress_at = now_s
        if self.yaw_mode == MODE_CORRECT and self.yaw_correction_started_at is None:
            self.yaw_correction_started_at = now_s
            self.last_yaw_progress_at = now_s
            self.last_global_yaw_progress_at = now_s

        stable_ok = (
            self.position_mode == MODE_HOLD
            and self.yaw_mode == MODE_HOLD
            and commands_zero
            and observation.distance_m <= self.config.position_restart_m
            and self.filtered_distance <= self.config.position_restart_m
            and abs_yaw_error <= self.config.yaw_restart_rad
            and self.filtered_abs_yaw_error <= self.config.yaw_restart_rad
            and observation.planar_speed_mps <= self.config.stable_linear_speed_mps
            and self.filtered_planar_speed <= self.config.stable_linear_speed_mps
            and abs(observation.yaw_speed_radps) <= self.config.stable_yaw_speed_radps
            and self.filtered_abs_yaw_speed <= self.config.stable_yaw_speed_radps
        )

        stable_elapsed = 0.0
        if stable_sample_gap_exceeded and self.stable_since is not None:
            events.append("stable_timer_reset_sample_gap")
            self.stable_since = None
            self.stable_sample_count = 0
        if not stable_ok:
            if self.stable_since is not None:
                events.append("stable_timer_reset")
            self.stable_since = None
            self.stable_sample_count = 0
        elif fresh_sample:
            if self.stable_since is None:
                self.stable_since = now_s
                self.stable_sample_count = 1
                events.append("stable_timer_start")
            else:
                self.stable_sample_count += 1
            stable_elapsed = max(0.0, now_s - self.stable_since)
            if (
                stable_elapsed >= self.config.stable_duration_s
                and self.stable_sample_count >= self.config.min_stable_samples
            ):
                self.command_vx = 0.0
                self.command_vy = 0.0
                self.command_vyaw = 0.0
                decision = self._terminal_decision(STATUS_SUCCEEDED, "continuous_stability", True)
                return FinalPoseDecision(
                    vx_mps=decision.vx_mps,
                    vy_mps=decision.vy_mps,
                    vyaw_radps=decision.vyaw_radps,
                    status=decision.status,
                    phase=decision.phase,
                    reason=decision.reason,
                    position_mode=decision.position_mode,
                    yaw_mode=decision.yaw_mode,
                    stable_elapsed_s=stable_elapsed,
                    stable_sample_count=self.stable_sample_count,
                    adaptive_min_yaw_speed_radps=decision.adaptive_min_yaw_speed_radps,
                    fresh_sample=decision.fresh_sample,
                    events=tuple(events),
                )
        elif self.stable_since is not None:
            stable_elapsed = max(0.0, now_s - self.stable_since)

        position_stuck = (
            self.position_mode == MODE_CORRECT
            and self.config.stuck_timeout_s > 0.0
            and self.position_correction_started_at is not None
            and now_s - self.position_correction_started_at >= self.config.stuck_timeout_s
            and self.position_progress_age(now_s) >= self.config.stuck_timeout_s
        )
        yaw_stuck = (
            self.yaw_mode == MODE_CORRECT
            and self.config.stuck_timeout_s > 0.0
            and self.yaw_correction_started_at is not None
            and now_s - self.yaw_correction_started_at >= self.config.stuck_timeout_s
            and self.yaw_progress_age(now_s) >= self.config.stuck_timeout_s
        )
        global_stuck_timeout = self.config.stuck_timeout_s * 2.0
        position_globally_stuck = (
            self.position_mode == MODE_CORRECT
            and global_stuck_timeout > 0.0
            and self.position_correction_started_at is not None
            and now_s - self.position_correction_started_at >= global_stuck_timeout
            and self.global_position_progress_age(now_s) >= global_stuck_timeout
        )
        yaw_globally_stuck = (
            self.yaw_mode == MODE_CORRECT
            and global_stuck_timeout > 0.0
            and self.yaw_correction_started_at is not None
            and now_s - self.yaw_correction_started_at >= global_stuck_timeout
            and self.global_yaw_progress_age(now_s) >= global_stuck_timeout
        )
        if (
            position_stuck
            or yaw_stuck
            or position_globally_stuck
            or yaw_globally_stuck
        ):
            if position_stuck and yaw_stuck:
                reason = "position_and_yaw_no_progress"
            elif position_stuck:
                reason = "position_no_progress"
            elif yaw_stuck:
                reason = "yaw_no_progress"
            elif position_globally_stuck and yaw_globally_stuck:
                reason = "position_and_yaw_no_global_progress"
            elif position_globally_stuck:
                reason = "position_no_global_progress"
            else:
                reason = "yaw_no_global_progress"
            return self._terminal_decision(STATUS_STUCK, reason, fresh_sample)

        if (
            not is_correcting
            and self.settling_since is not None
            and now_s - self.settling_since >= self.config.settle_timeout_s
        ):
            return self._terminal_decision(
                STATUS_SETTLE_FAILED,
                "pose_or_velocity_did_not_settle",
                fresh_sample,
            )

        if is_correcting:
            phase = "final_pose_correcting"
        elif not commands_zero:
            phase = "final_pose_braking"
        else:
            phase = "final_pose_settling"

        decision = self._decision(
            status=STATUS_RUNNING,
            phase=phase,
            reason="",
            fresh_sample=fresh_sample,
            events=tuple(events),
        )
        return FinalPoseDecision(
            vx_mps=decision.vx_mps,
            vy_mps=decision.vy_mps,
            vyaw_radps=decision.vyaw_radps,
            status=decision.status,
            phase=decision.phase,
            reason=decision.reason,
            position_mode=decision.position_mode,
            yaw_mode=decision.yaw_mode,
            stable_elapsed_s=stable_elapsed,
            stable_sample_count=decision.stable_sample_count,
            adaptive_min_yaw_speed_radps=decision.adaptive_min_yaw_speed_radps,
            fresh_sample=decision.fresh_sample,
            events=decision.events,
        )
