import math
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

from final_pose_control import (
    MODE_BRAKE,
    MODE_CORRECT,
    MODE_HOLD,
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


def make_config(**overrides: float) -> FinalPoseConfig:
    values = {
        "position_stop_m": 0.04,
        "position_restart_m": 0.06,
        "yaw_stop_rad": math.radians(4.0),
        "yaw_restart_rad": math.radians(6.0),
        "stable_duration_s": 0.50,
        "settle_timeout_s": 3.0,
        "stable_linear_speed_mps": 0.02,
        "stable_yaw_speed_radps": 0.03,
        "min_stable_samples": 3,
        "max_stable_sample_gap_s": 0.15,
        "min_translation_speed_mps": 0.08,
        "max_translation_speed_mps": 0.30,
        "max_yaw_speed_radps": 0.45,
        "min_yaw_speed_radps": 0.20,
        "distance_kp": 0.8,
        "yaw_kp": 1.2,
        "yaw_kd": 0.35,
        "linear_accel_limit_mps2": 1.0,
        "linear_brake_accel_limit_mps2": 3.0,
        "yaw_accel_limit_radps2": 1.5,
        "control_period_s": 0.05,
        "yaw_response_timeout_s": 0.50,
        "yaw_boost_step_radps": 0.05,
        "stuck_timeout_s": 1.0,
        "position_progress_epsilon_m": 0.005,
        "yaw_progress_epsilon_rad": math.radians(1.0),
        "max_correction_distance_m": 0.35,
        "deadline_s": 10.0,
        "filter_alpha": 1.0,
    }
    values.update(overrides)
    return FinalPoseConfig(**values)


def observation(
    sample_id: int,
    *,
    distance_m: float = 0.0,
    yaw_error_deg: float = 0.0,
    planar_speed_mps: float = 0.0,
    yaw_speed_radps: float = 0.0,
    error_forward_m: Optional[float] = None,
    error_left_m: float = 0.0,
) -> FinalPoseObservation:
    if error_forward_m is None:
        error_forward_m = distance_m
    return FinalPoseObservation(
        sample_id=sample_id,
        distance_m=distance_m,
        error_forward_m=error_forward_m,
        error_left_m=error_left_m,
        yaw_error_rad=math.radians(yaw_error_deg),
        planar_speed_mps=planar_speed_mps,
        yaw_speed_radps=yaw_speed_radps,
    )


class FinalPoseControllerRegressionTest(unittest.TestCase):
    def test_inside_yaw_stop_gate_but_still_rotating_enters_brake(self) -> None:
        controller = FinalPoseController(make_config())

        decision = controller.step(
            observation(1, yaw_error_deg=3.9, yaw_speed_radps=0.192),
            0.0,
        )

        self.assertEqual(decision.status, STATUS_RUNNING)
        self.assertEqual(decision.yaw_mode, MODE_BRAKE)
        self.assertNotEqual(decision.yaw_mode, MODE_HOLD)
        self.assertLess(decision.vyaw_radps, 0.0)
        self.assertEqual(decision.stable_sample_count, 0)

    def test_yaw_brake_never_keeps_a_propelling_slew_tail(self) -> None:
        controller = FinalPoseController(make_config(stuck_timeout_s=5.0))
        decision = None
        for sample_id in range(1, 7):
            decision = controller.step(
                observation(sample_id, yaw_error_deg=20.0),
                (sample_id - 1) * 0.05,
            )
        self.assertIsNotNone(decision)
        self.assertGreater(decision.vyaw_radps, 0.30)

        braking = controller.step(
            observation(7, yaw_error_deg=3.9, yaw_speed_radps=0.05),
            0.30,
        )

        self.assertEqual(braking.yaw_mode, MODE_BRAKE)
        self.assertEqual(braking.vyaw_radps, 0.0)
        self.assertIn("yaw_brake_propelling_tail_zeroed", braking.events)

    def test_yaw_rebound_crossing_outer_gate_restarts_immediately(self) -> None:
        controller = FinalPoseController(make_config(filter_alpha=0.2))
        first = controller.step(observation(1, yaw_error_deg=3.0), 0.0)
        self.assertEqual(first.yaw_mode, MODE_HOLD)
        self.assertEqual(first.stable_sample_count, 1)

        rebound = controller.step(observation(2, yaw_error_deg=7.0), 0.1)

        self.assertEqual(rebound.status, STATUS_RUNNING)
        self.assertEqual(rebound.yaw_mode, MODE_CORRECT)
        self.assertGreater(rebound.vyaw_radps, 0.0)
        self.assertEqual(rebound.stable_sample_count, 0)
        self.assertIn("yaw_restart_outer_gate", rebound.events)
        self.assertIn("stable_timer_reset", rebound.events)

    def test_real_183354_slow_yaw_convergence_is_not_stuck(self) -> None:
        controller = FinalPoseController(
            make_config(
                stuck_timeout_s=3.0,
                yaw_progress_epsilon_rad=math.radians(0.25),
                max_stable_sample_gap_s=0.60,
                filter_alpha=1.0,
            )
        )
        # Checkpoints from samples 290/295/300/305/310/315/320 plus
        # the pre-StopMove failure observation recorded in events.csv.
        trace = (
            (0.000, 0.012155569, -6.396226, 0.010304, -0.069242179),
            (0.494, 0.012447326, -6.555561, 0.000217, 0.018109493),
            (0.995, 0.012079976, -6.226510, 0.000001, -0.045806367),
            (1.489, 0.011653847, -6.068343, 0.005821, -0.061785329),
            (1.989, 0.012395717, -5.948610, 0.015377, 0.088416941),
            (2.495, 0.011807422, -6.210479, 0.000000, 0.041545309),
            (3.003, 0.012438888, -6.090479, 0.000004, -0.092677996),
            (3.100, 0.012441770, -5.856074, 0.009000, -0.045000000),
        )

        for sample_id, (now, distance, yaw_error, speed, yaw_speed) in enumerate(
            trace,
            start=1,
        ):
            decision = controller.step(
                observation(
                    sample_id,
                    distance_m=distance,
                    yaw_error_deg=yaw_error,
                    planar_speed_mps=speed,
                    yaw_speed_radps=yaw_speed,
                ),
                now,
            )
            self.assertEqual(decision.status, STATUS_RUNNING)
            self.assertEqual(decision.yaw_mode, MODE_CORRECT)

        self.assertNotEqual(decision.status, STATUS_SUCCEEDED)

    def test_brake_restarts_early_when_yaw_is_moving_away(self) -> None:
        controller = FinalPoseController(
            make_config(
                min_yaw_speed_radps=0.35,
                stuck_timeout_s=6.0,
                yaw_progress_epsilon_rad=math.radians(0.25),
                yaw_response_timeout_s=10.0,
                filter_alpha=1.0,
            )
        )
        braking = controller.step(
            observation(1, distance_m=0.039, yaw_error_deg=-3.94, yaw_speed_radps=-0.048),
            0.0,
        )
        self.assertEqual(braking.yaw_mode, MODE_BRAKE)

        first_away_sample = controller.step(
            observation(2, distance_m=0.039, yaw_error_deg=-4.01, yaw_speed_radps=0.066),
            0.10,
        )
        self.assertEqual(first_away_sample.yaw_mode, MODE_BRAKE)

        restarted = controller.step(
            observation(3, distance_m=0.039, yaw_error_deg=-4.54, yaw_speed_radps=0.133),
            0.20,
        )
        self.assertEqual(restarted.status, STATUS_RUNNING)
        self.assertEqual(restarted.yaw_mode, MODE_CORRECT)
        self.assertIn("yaw_brake_moving_away_restart", restarted.events)
        self.assertLess(restarted.vyaw_radps, 0.0)

        stronger = controller.step(
            observation(4, distance_m=0.039, yaw_error_deg=-5.21, yaw_speed_radps=0.084),
            0.30,
        )
        stronger = controller.step(
            observation(5, distance_m=0.039, yaw_error_deg=-5.68, yaw_speed_radps=0.042),
            0.40,
        )
        self.assertLess(stronger.vyaw_radps, -0.18)

        for sample_id, (now, yaw_error, yaw_speed) in enumerate(
            ((0.50, -6.00, 0.065), (1.0, -5.90, -0.022), (2.0, -5.60, -0.020), (3.0, -5.23, -0.030)),
            start=6,
        ):
            recovered = controller.step(
                observation(
                    sample_id,
                    distance_m=0.040,
                    yaw_error_deg=yaw_error,
                    yaw_speed_radps=yaw_speed,
                ),
                now,
            )
            self.assertEqual(recovered.status, STATUS_RUNNING)
            self.assertEqual(recovered.yaw_mode, MODE_CORRECT)

    def test_restarted_yaw_episode_counts_progress_without_beating_prebrake_best(self) -> None:
        controller = FinalPoseController(
            make_config(
                stuck_timeout_s=3.0,
                yaw_progress_epsilon_rad=math.radians(0.25),
                yaw_response_timeout_s=10.0,
                filter_alpha=0.2,
            )
        )
        controller.step(
            observation(1, yaw_error_deg=-4.30, yaw_speed_radps=-0.04),
            0.0,
        )
        braking = controller.step(
            observation(2, yaw_error_deg=-3.94, yaw_speed_radps=-0.048),
            0.10,
        )
        self.assertEqual(braking.yaw_mode, MODE_BRAKE)
        controller.step(
            observation(3, yaw_error_deg=-4.01, yaw_speed_radps=0.066),
            0.20,
        )
        restarted = controller.step(
            observation(4, yaw_error_deg=-4.54, yaw_speed_radps=0.133),
            0.30,
        )
        self.assertEqual(restarted.yaw_mode, MODE_CORRECT)
        self.assertAlmostEqual(
            math.degrees(controller.yaw_progress_anchor),
            4.54,
            places=6,
        )

        decision = restarted
        for sample_id in range(5, 35):
            now = 0.30 + (sample_id - 4) * 0.10
            # Slow recovery remains outside the pre-BRAKE best of 3.94 deg,
            # but it is real progress from this episode's 4.54 deg rebound.
            yaw_error = -(4.54 - (sample_id - 4) * 0.015)
            decision = controller.step(
                observation(
                    sample_id,
                    yaw_error_deg=yaw_error,
                    yaw_speed_radps=-0.04,
                ),
                now,
            )
            self.assertEqual(decision.status, STATUS_RUNNING)

        self.assertGreater(math.degrees(controller.yaw_progress_anchor), 3.94)
        self.assertGreater(controller.last_yaw_progress_at, 2.0)
        self.assertEqual(decision.yaw_mode, MODE_CORRECT)

    def test_184427_rebound_peak_is_rebased_before_recovery_progress(self) -> None:
        controller = FinalPoseController(
            make_config(
                stuck_timeout_s=3.0,
                yaw_progress_epsilon_rad=math.radians(0.25),
                yaw_response_timeout_s=10.0,
                filter_alpha=0.2,
            )
        )
        trace = (
            (0.00, -4.30, -0.040),
            (0.10, -3.94, -0.048),
            (0.20, -4.01, 0.066),
            (0.30, -4.54, 0.133),
            (0.40, -5.21, 0.084),
            (0.50, -5.68, 0.042),
            (0.60, -6.00, 0.065),
            (0.70, -6.16, 0.030),
        )
        decision = None
        for sample_id, (now, yaw_error, yaw_speed) in enumerate(trace, start=1):
            decision = controller.step(
                observation(
                    sample_id,
                    yaw_error_deg=yaw_error,
                    yaw_speed_radps=yaw_speed,
                ),
                now,
            )
            self.assertEqual(decision.status, STATUS_RUNNING)

        self.assertEqual(controller.yaw_progress_episode, 2)
        self.assertAlmostEqual(
            math.degrees(controller.yaw_progress_anchor),
            6.16,
            places=6,
        )
        self.assertFalse(controller.yaw_progress_seen)

        for sample_id in range(9, 35):
            now = 0.70 + (sample_id - 8) * 0.10
            yaw_error = -(6.16 - (sample_id - 8) * 0.04)
            decision = controller.step(
                observation(
                    sample_id,
                    yaw_error_deg=yaw_error,
                    yaw_speed_radps=-0.04,
                ),
                now,
            )
            self.assertEqual(decision.status, STATUS_RUNNING)

        self.assertTrue(controller.yaw_progress_seen)
        self.assertGreater(controller.last_yaw_progress_at, 0.70)
        self.assertGreater(math.degrees(controller.best_abs_yaw_error), 3.69)
        self.assertEqual(decision.yaw_mode, MODE_CORRECT)

    def test_yaw_gate_oscillation_still_becomes_stuck(self) -> None:
        controller = FinalPoseController(
            make_config(
                stuck_timeout_s=1.0,
                yaw_progress_epsilon_rad=math.radians(0.25),
                yaw_response_timeout_s=10.0,
                filter_alpha=1.0,
            )
        )
        decision = controller.step(observation(1, yaw_error_deg=4.0), 0.0)
        for sample_id in range(2, 20):
            now = (sample_id - 1) * 0.20
            yaw_error = 6.1 if sample_id % 2 == 0 else 4.0
            decision = controller.step(
                observation(sample_id, yaw_error_deg=yaw_error),
                now,
            )
            if decision.status != STATUS_RUNNING:
                break

        self.assertEqual(decision.status, STATUS_STUCK)
        self.assertEqual(decision.reason, "yaw_no_progress")

    def test_gradual_yaw_gate_cycles_cannot_evade_global_progress_watchdog(self) -> None:
        controller = FinalPoseController(
            make_config(
                stuck_timeout_s=1.0,
                stable_duration_s=100.0,
                settle_timeout_s=100.0,
                yaw_progress_epsilon_rad=math.radians(0.25),
                yaw_response_timeout_s=10.0,
                deadline_s=20.0,
                filter_alpha=0.2,
            )
        )
        decision = controller.step(observation(1, yaw_error_deg=3.9), 0.0)
        sample_id = 1
        now = 0.0
        for _ in range(12):
            for yaw_error in (6.1, 5.8, 5.5, 5.2, 4.9, 4.6, 4.3, 4.1, 3.9):
                sample_id += 1
                now += 0.10
                decision = controller.step(
                    observation(
                        sample_id,
                        yaw_error_deg=yaw_error,
                        yaw_speed_radps=0.04 if yaw_error < 6.1 else 0.0,
                    ),
                    now,
                )
                if decision.status != STATUS_RUNNING:
                    break
            if decision.status != STATUS_RUNNING:
                break

        self.assertEqual(decision.status, STATUS_STUCK)
        self.assertEqual(decision.reason, "yaw_no_global_progress")
        self.assertLess(controller.yaw_progress_age(now), 1.0)
        self.assertGreaterEqual(controller.global_yaw_progress_age(now), 2.0)

    def test_long_hold_does_not_consume_yaw_correction_watchdog(self) -> None:
        controller = FinalPoseController(
            make_config(
                stuck_timeout_s=1.0,
                stable_duration_s=100.0,
                settle_timeout_s=100.0,
                deadline_s=20.0,
                filter_alpha=1.0,
            )
        )
        controller.step(observation(1, yaw_error_deg=7.0), 0.0)
        held = controller.step(observation(2, yaw_error_deg=3.0), 0.10)
        self.assertEqual(held.yaw_mode, MODE_HOLD)

        restarted = controller.step(observation(3, yaw_error_deg=7.0), 5.0)

        self.assertEqual(restarted.status, STATUS_RUNNING)
        self.assertEqual(restarted.yaw_mode, MODE_CORRECT)
        self.assertLess(controller.yaw_progress_age(5.0), 0.2)

    def test_position_progress_cannot_hide_stuck_yaw(self) -> None:
        controller = FinalPoseController(
            make_config(
                stuck_timeout_s=1.0,
                yaw_response_timeout_s=10.0,
                filter_alpha=1.0,
            )
        )
        controller.step(observation(1, distance_m=0.10, yaw_error_deg=10.0), 0.0)
        controller.step(observation(2, distance_m=0.09, yaw_error_deg=10.0), 0.50)
        stuck = controller.step(
            observation(3, distance_m=0.08, yaw_error_deg=10.0),
            1.0,
        )

        self.assertEqual(stuck.status, STATUS_STUCK)
        self.assertEqual(stuck.reason, "yaw_no_progress")

    def test_yaw_floor_never_replaces_a_pd_braking_command(self) -> None:
        controller = FinalPoseController(make_config())

        decision = controller.step(
            observation(1, yaw_error_deg=5.0, yaw_speed_radps=0.50),
            0.0,
        )

        self.assertEqual(decision.yaw_mode, MODE_CORRECT)
        self.assertLess(decision.vyaw_radps, 0.0)
        self.assertLess(abs(decision.vyaw_radps), decision.adaptive_min_yaw_speed_radps)

    def test_each_real_floor_boost_gets_watchdog_grace_but_max_does_not(self) -> None:
        controller = FinalPoseController(make_config(stuck_timeout_s=1.0))
        boost_times = []
        decision = None
        terminal_time = 0.0

        for sample_id in range(200):
            terminal_time = sample_id * 0.05
            decision = controller.step(
                observation(sample_id, yaw_error_deg=10.0),
                terminal_time,
            )
            if any(event.startswith("yaw_floor_boost:") for event in decision.events):
                boost_times.append(terminal_time)
            if decision.status != STATUS_RUNNING:
                break

        self.assertIsNotNone(decision)
        self.assertEqual(decision.status, STATUS_STUCK)
        self.assertGreaterEqual(len(boost_times), 1)
        self.assertAlmostEqual(decision.adaptive_min_yaw_speed_radps, 0.45)
        self.assertGreaterEqual(terminal_time, boost_times[-1] + 1.0 - 1e-9)

    def test_real_181726_trace_restarts_and_recovers(self) -> None:
        controller = FinalPoseController(make_config(filter_alpha=0.2, deadline_s=10.0))

        controller.step(
            observation(
                270,
                distance_m=0.06484,
                yaw_error_deg=-4.06,
                yaw_speed_radps=-0.0905,
            ),
            0.00,
        )
        controller.step(
            observation(
                271,
                distance_m=0.06480,
                yaw_error_deg=-3.80,
                yaw_speed_radps=0.056,
            ),
            0.05,
        )
        still_rotating = controller.step(
            observation(
                272,
                distance_m=0.06486,
                yaw_error_deg=-4.34,
                yaw_speed_radps=0.192,
            ),
            0.10,
        )
        self.assertEqual(still_rotating.status, STATUS_RUNNING)
        self.assertEqual(still_rotating.yaw_mode, MODE_BRAKE)
        self.assertEqual(still_rotating.stable_sample_count, 0)

        raw_rebound = controller.step(
            observation(274, distance_m=0.06490, yaw_error_deg=-6.0004),
            0.15,
        )
        self.assertEqual(raw_rebound.yaw_mode, MODE_CORRECT)
        self.assertIn("yaw_restart_outer_gate", raw_rebound.events)
        self.assertLess(controller.filtered_abs_yaw_error, math.radians(6.0))

        coupled = controller.step(
            observation(286, distance_m=0.060014, yaw_error_deg=-9.30),
            0.20,
        )
        self.assertEqual(coupled.position_mode, MODE_CORRECT)
        self.assertEqual(coupled.yaw_mode, MODE_CORRECT)
        self.assertGreater(abs(coupled.vx_mps) + abs(coupled.vy_mps), 0.0)
        self.assertLess(coupled.vyaw_radps, 0.0)

        position_good_yaw_bad = controller.step(
            observation(
                288,
                distance_m=0.03659,
                yaw_error_deg=-9.94,
                planar_speed_mps=0.218,
                yaw_speed_radps=0.102,
            ),
            0.25,
        )
        self.assertEqual(position_good_yaw_bad.status, STATUS_RUNNING)
        self.assertEqual(position_good_yaw_bad.position_mode, MODE_BRAKE)
        self.assertEqual(position_good_yaw_bad.yaw_mode, MODE_CORRECT)

        recovered = position_good_yaw_bad
        for offset in range(1, 100):
            recovered = controller.step(
                observation(288 + offset, distance_m=0.03, yaw_error_deg=-3.0),
                0.25 + offset * 0.05,
            )
            if recovered.status != STATUS_RUNNING:
                break

        self.assertEqual(recovered.status, STATUS_SUCCEEDED)

    def test_translation_and_yaw_remain_coupled_when_yaw_worsens(self) -> None:
        controller = FinalPoseController(make_config())
        first = controller.step(
            observation(1, distance_m=0.07, yaw_error_deg=8.0),
            0.0,
        )

        self.assertEqual(first.status, STATUS_RUNNING)
        self.assertEqual(first.position_mode, MODE_CORRECT)
        self.assertEqual(first.yaw_mode, MODE_CORRECT)
        self.assertGreater(first.vx_mps, 0.0)
        self.assertGreater(first.vyaw_radps, 0.0)

        worsened = controller.step(
            observation(
                2,
                distance_m=0.065,
                error_forward_m=0.04,
                error_left_m=0.051,
                yaw_error_deg=11.0,
            ),
            0.05,
        )

        self.assertEqual(worsened.status, STATUS_RUNNING)
        self.assertEqual(worsened.position_mode, MODE_CORRECT)
        self.assertEqual(worsened.yaw_mode, MODE_CORRECT)
        self.assertGreater(abs(worsened.vx_mps) + abs(worsened.vy_mps), 0.0)
        self.assertGreater(worsened.vyaw_radps, 0.0)

    def test_stability_timer_requires_one_contiguous_interval(self) -> None:
        controller = FinalPoseController(make_config())
        controller.step(observation(1), 0.0)
        before_break = controller.step(observation(2), 0.10)
        self.assertEqual(before_break.stable_sample_count, 2)

        broken = controller.step(
            observation(3, yaw_speed_radps=0.04),
            0.11,
        )
        self.assertEqual(broken.status, STATUS_RUNNING)
        self.assertEqual(broken.yaw_mode, MODE_BRAKE)
        self.assertLess(broken.vyaw_radps, 0.0)
        self.assertEqual(broken.stable_sample_count, 0)
        self.assertIn("stable_timer_reset", broken.events)
        self.assertIn("yaw_hold_to_brake_speed", broken.events)

        restarted = controller.step(observation(4), 0.20)
        controller.step(observation(5), 0.30)
        controller.step(observation(6), 0.40)
        controller.step(observation(7), 0.50)
        not_long_enough = controller.step(observation(8), 0.60)
        self.assertEqual(restarted.stable_sample_count, 1)
        self.assertEqual(not_long_enough.status, STATUS_RUNNING)

        succeeded = controller.step(observation(9), 0.71)
        self.assertEqual(succeeded.status, STATUS_SUCCEEDED)
        self.assertGreaterEqual(succeeded.stable_elapsed_s, 0.50)

    def test_position_hold_reenters_brake_when_measured_speed_rises(self) -> None:
        controller = FinalPoseController(make_config())
        held = controller.step(observation(1, distance_m=0.03), 0.0)
        self.assertEqual(held.position_mode, MODE_HOLD)

        disturbed = controller.step(
            observation(2, distance_m=0.03, planar_speed_mps=0.03),
            0.05,
        )

        self.assertEqual(disturbed.status, STATUS_RUNNING)
        self.assertEqual(disturbed.position_mode, MODE_BRAKE)
        self.assertEqual(disturbed.stable_sample_count, 0)
        self.assertIn("position_hold_to_brake_speed", disturbed.events)

    def test_fresh_sample_gap_resets_contiguous_stability(self) -> None:
        controller = FinalPoseController(make_config())
        controller.step(observation(1), 0.0)

        second = controller.step(observation(2), 1.0)

        self.assertEqual(second.status, STATUS_RUNNING)
        self.assertEqual(second.stable_sample_count, 1)
        self.assertIn("stable_timer_reset_sample_gap", second.events)

        third = controller.step(observation(3), 1.02)
        self.assertEqual(third.status, STATUS_RUNNING)
        self.assertEqual(third.stable_sample_count, 2)

        for sample_id, now in enumerate(
            (1.12, 1.22, 1.32, 1.42),
            start=4,
        ):
            still_running = controller.step(observation(sample_id), now)
            self.assertEqual(still_running.status, STATUS_RUNNING)
        succeeded = controller.step(observation(8), 1.52)
        self.assertEqual(succeeded.status, STATUS_SUCCEEDED)

    def test_duplicate_robot_timestamp_fails_closed_after_freshness_limit(self) -> None:
        controller = FinalPoseController(make_config())
        controller.step(observation(1, yaw_error_deg=10.0), 0.0)

        stale = controller.step(observation(1, yaw_error_deg=10.0), 0.151)

        self.assertEqual(stale.status, STATUS_UNSAFE)
        self.assertEqual(stale.reason, "stale_robot_state_sample")
        self.assertFalse(stale.fresh_sample)
        self.assertEqual(
            (stale.vx_mps, stale.vy_mps, stale.vyaw_radps),
            (0.0, 0.0, 0.0),
        )

    def test_gate_oscillation_cannot_evade_no_progress_watchdog(self) -> None:
        controller = FinalPoseController(make_config(stuck_timeout_s=1.0))
        decision = controller.step(observation(1, distance_m=0.04), 0.0)
        events = list(decision.events)

        for sample_id in range(2, 20):
            now = (sample_id - 1) * 0.20
            distance = 0.061 if sample_id % 2 == 0 else 0.04
            decision = controller.step(
                observation(sample_id, distance_m=distance),
                now,
            )
            events.extend(decision.events)
            if decision.status != STATUS_RUNNING:
                break

        self.assertEqual(decision.status, STATUS_STUCK)
        self.assertEqual(decision.reason, "position_no_progress")
        self.assertIn("position_restart_outer_gate", events)

    def test_gradual_position_gate_cycles_cannot_evade_global_watchdog(self) -> None:
        controller = FinalPoseController(
            make_config(
                stuck_timeout_s=1.0,
                stable_duration_s=100.0,
                settle_timeout_s=100.0,
                deadline_s=20.0,
                filter_alpha=0.2,
            )
        )
        decision = controller.step(observation(1, distance_m=0.03), 0.0)
        sample_id = 1
        now = 0.0
        for _ in range(12):
            for distance in (0.061, 0.058, 0.055, 0.052, 0.049, 0.046, 0.043, 0.040):
                sample_id += 1
                now += 0.10
                decision = controller.step(
                    observation(sample_id, distance_m=distance),
                    now,
                )
                if decision.status != STATUS_RUNNING:
                    break
            if decision.status != STATUS_RUNNING:
                break

        self.assertEqual(decision.status, STATUS_STUCK)
        self.assertEqual(decision.reason, "position_no_global_progress")
        self.assertLess(controller.position_progress_age(now), 1.0)
        self.assertGreaterEqual(controller.global_position_progress_age(now), 2.0)

    def test_settle_timeout_is_distinct_and_terminal_commands_are_zero(self) -> None:
        controller = FinalPoseController(
            make_config(settle_timeout_s=0.30, stuck_timeout_s=5.0)
        )
        controller.step(observation(1, planar_speed_mps=0.10), 0.0)
        controller.step(observation(2, planar_speed_mps=0.10), 0.15)

        failed = controller.step(observation(3, planar_speed_mps=0.10), 0.30)

        self.assertEqual(failed.status, STATUS_SETTLE_FAILED)
        self.assertEqual(failed.reason, "pose_or_velocity_did_not_settle")
        self.assertEqual((failed.vx_mps, failed.vy_mps, failed.vyaw_radps), (0.0, 0.0, 0.0))

    def test_position_brake_uses_bounded_stronger_deceleration_and_waits_for_speed(self) -> None:
        controller = FinalPoseController(make_config(stuck_timeout_s=5.0))
        approaching = None
        for sample_id in range(1, 7):
            approaching = controller.step(
                observation(sample_id, distance_m=0.34),
                (sample_id - 1) * 0.05,
            )
        self.assertIsNotNone(approaching)
        self.assertAlmostEqual(approaching.vx_mps, 0.272)

        braking = controller.step(
            observation(7, distance_m=0.03, planar_speed_mps=0.10),
            0.30,
        )

        self.assertEqual(braking.status, STATUS_RUNNING)
        self.assertEqual(braking.position_mode, MODE_BRAKE)
        self.assertAlmostEqual(braking.vx_mps, 0.122)
        self.assertLessEqual(
            approaching.vx_mps - braking.vx_mps,
            controller.config.linear_brake_accel_limit_mps2
            * controller.config.control_period_s
            + 1e-12,
        )
        self.assertEqual(braking.stable_sample_count, 0)

        stopped_command = controller.step(
            observation(8, distance_m=0.03, planar_speed_mps=0.10),
            0.35,
        )
        self.assertEqual(stopped_command.position_mode, MODE_BRAKE)
        self.assertEqual((stopped_command.vx_mps, stopped_command.vy_mps), (0.0, 0.0))

    def test_sub_epsilon_noise_does_not_extend_stuck_timeout(self) -> None:
        controller = FinalPoseController(make_config(stuck_timeout_s=1.0))
        controller.step(observation(1, distance_m=0.10), 0.0)
        controller.step(observation(2, distance_m=0.098), 0.50)

        stuck = controller.step(observation(3, distance_m=0.096), 1.0)

        self.assertEqual(stuck.status, STATUS_STUCK)
        self.assertEqual(stuck.reason, "position_no_progress")
        self.assertEqual((stuck.vx_mps, stuck.vy_mps, stuck.vyaw_radps), (0.0, 0.0, 0.0))

    def test_progress_never_extends_absolute_deadline(self) -> None:
        controller = FinalPoseController(make_config(deadline_s=2.0, stuck_timeout_s=5.0))
        controller.step(observation(1, distance_m=0.20), 0.0)
        controller.step(observation(2, distance_m=0.10), 1.99)

        deadline = controller.step(observation(3), 2.0)

        self.assertEqual(deadline.status, STATUS_DEADLINE)
        self.assertEqual(deadline.reason, "absolute_deadline")
        self.assertEqual((deadline.vx_mps, deadline.vy_mps, deadline.vyaw_radps), (0.0, 0.0, 0.0))

    def test_outside_local_correction_radius_is_terminal_and_zero(self) -> None:
        controller = FinalPoseController(make_config())

        unsafe = controller.step(observation(1, distance_m=0.36), 0.0)

        self.assertEqual(unsafe.status, STATUS_UNSAFE)
        self.assertEqual(unsafe.reason, "position_error_outside_correction_radius")
        self.assertEqual((unsafe.vx_mps, unsafe.vy_mps, unsafe.vyaw_radps), (0.0, 0.0, 0.0))

        repeated = controller.step(observation(2, distance_m=0.0), 0.1)
        self.assertEqual(repeated.status, STATUS_UNSAFE)
        self.assertEqual((repeated.vx_mps, repeated.vy_mps, repeated.vyaw_radps), (0.0, 0.0, 0.0))

    def test_inertial_coupled_plant_converges_without_fixed_passes(self) -> None:
        controller = FinalPoseController(
            make_config(
                position_stop_m=0.0375,
                min_translation_speed_mps=0.30,
                filter_alpha=0.2,
                stuck_timeout_s=3.0,
                deadline_s=20.0,
            )
        )
        error_forward = 0.08
        error_left = 0.03
        yaw_error = math.radians(8.0)
        measured_vx = 0.0
        measured_vy = 0.0
        measured_yaw_speed = 0.0
        decision = None
        events = []

        for sample_id in range(400):
            now = sample_id * 0.05
            decision = controller.step(
                FinalPoseObservation(
                    sample_id=sample_id,
                    distance_m=math.hypot(error_forward, error_left),
                    error_forward_m=error_forward,
                    error_left_m=error_left,
                    yaw_error_rad=yaw_error,
                    planar_speed_mps=math.hypot(measured_vx, measured_vy),
                    yaw_speed_radps=measured_yaw_speed,
                ),
                now,
            )
            events.extend(decision.events)
            if decision.status != STATUS_RUNNING:
                break

            # Simple first-order plant with enough inertia to exercise the
            # BRAKE/HOLD path without relying on fixed correction passes.
            response_fraction = 0.05 / 0.20
            measured_vx += response_fraction * (decision.vx_mps - measured_vx)
            measured_vy += response_fraction * (decision.vy_mps - measured_vy)
            measured_yaw_speed += response_fraction * (
                decision.vyaw_radps - measured_yaw_speed
            )
            error_forward -= measured_vx * 0.05
            error_left -= measured_vy * 0.05
            yaw_error -= measured_yaw_speed * 0.05

        self.assertIsNotNone(decision)
        self.assertEqual(decision.status, STATUS_SUCCEEDED)
        self.assertIn("position_correct_to_brake", events)
        self.assertIn("position_brake_to_hold", events)
        self.assertLessEqual(math.hypot(error_forward, error_left), 0.06)
        self.assertLessEqual(abs(yaw_error), math.radians(6.0))


class FinalPoseMainWiringTest(unittest.TestCase):
    def test_default_cli_maps_to_independent_inner_and_restart_gates(self) -> None:
        import go2_waypoint_nav_capture as navigation

        args = navigation.parse_args(["--waypoints", "unused.json"])
        navigation.validate_args(args)
        config = navigation.build_final_pose_config(args, deadline=123.0)

        self.assertAlmostEqual(config.position_stop_m, 0.0375)
        self.assertAlmostEqual(config.position_restart_m, 0.0600)
        self.assertAlmostEqual(math.degrees(config.yaw_stop_rad), 4.0)
        self.assertAlmostEqual(math.degrees(config.yaw_restart_rad), 6.0)
        self.assertNotAlmostEqual(math.degrees(config.yaw_restart_rad), 10.0)
        self.assertAlmostEqual(config.position_progress_epsilon_m, 0.002)
        self.assertAlmostEqual(math.degrees(config.yaw_progress_epsilon_rad), 0.25)
        self.assertAlmostEqual(config.stuck_timeout_s, 6.0)
        self.assertAlmostEqual(config.linear_brake_accel_limit_mps2, 3.0)
        self.assertAlmostEqual(config.max_stable_sample_gap_s, 0.15)
        self.assertEqual(config.deadline_s, 123.0)

    def test_navigation_hands_final_phase_to_one_coupled_loop(self) -> None:
        import go2_waypoint_nav_capture as navigation

        args = navigation.parse_args(["--waypoints", "unused.json"])
        state = SimpleNamespace(
            x_m=1.0,
            y_m=2.0,
            yaw_rad=0.0,
            vx_mps=0.0,
            vy_mps=0.0,
            yaw_speed_radps=0.0,
        )

        class FakeLatestState:
            def get_with_age(self):
                return state, 0.0

        target = navigation.Waypoint(
            index=1,
            name="target",
            x_m=1.0,
            y_m=2.0,
            z_m=0.0,
            yaw_rad=0.0,
        )
        with patch.object(navigation, "run_final_pose_closed_loop") as coupled:
            navigation.run_smooth_pose_navigation(
                sport=object(),
                latest_state=FakeLatestState(),
                collector=navigation.NoCaptureCollector(),
                target_waypoint=target,
                args=args,
            )

        coupled.assert_called_once()

    def test_final_loop_rejects_stale_state_before_sending_motion(self) -> None:
        import go2_waypoint_nav_capture as navigation

        args = navigation.parse_args(["--waypoints", "unused.json"])

        class StaleLatestState:
            def get_with_age(self):
                return SimpleNamespace(), 0.16

        class FakeSport:
            def __init__(self):
                self.stop_calls = 0
                self.move_calls = []

            def StopMove(self):
                self.stop_calls += 1
                return 0

            def Move(self, vx, vy, vyaw):
                self.move_calls.append((vx, vy, vyaw))
                return 0

        sport = FakeSport()
        target = navigation.Waypoint(1, "target", 0.0, 0.0, 0.0, 0.0)
        with patch.object(navigation.time, "sleep", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "current state is stale"):
                navigation.run_final_pose_closed_loop(
                    sport=sport,
                    latest_state=StaleLatestState(),
                    collector=navigation.NoCaptureCollector(),
                    target_waypoint=target,
                    args=args,
                    deadline=100.0,
                )

        self.assertEqual(sport.stop_calls, 1)
        self.assertEqual(sport.move_calls, [(0.0, 0.0, 0.0)])

    def test_navigation_inputs_fail_closed_on_nonfinite_values(self) -> None:
        import go2_waypoint_nav_capture as navigation

        invalid_state = SimpleNamespace(
            x_m=math.nan,
            y_m=0.0,
            yaw_rad=0.0,
            vx_mps=0.0,
            vy_mps=0.0,
            yaw_speed_radps=0.0,
        )

        class InvalidLatestState:
            def get_with_age(self):
                return invalid_state, 0.0

        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            navigation.require_state(InvalidLatestState(), 0.5)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            navigation.clamp(math.nan, -0.45, 0.45)

        args = navigation.parse_args(
            ["--waypoints", "unused.json", "--forward-speed", "nan"]
        )
        with self.assertRaisesRegex(ValueError, "must be finite"):
            navigation.validate_args(args)


if __name__ == "__main__":
    unittest.main()
