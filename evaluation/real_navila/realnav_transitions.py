"""Transition and reward construction for real-robot NaVILA rollouts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

from evaluation.real_navila.realnav_actions import candidate_scores_to_state, parsed_action_to_id, state_vector_is_valid


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def record_execution_reward(record: Dict) -> Tuple[float, Dict[str, float]]:
    """Small controller-quality reward; task success remains dominant."""

    primitives = record.get("primitive_results") or []
    if not primitives:
        return 0.0, {"execution": 0.0, "timeout": 0.0, "step_cost": 0.0}

    action = record.get("parsed_action", {}).get("action")
    timed_out = any(bool(item.get("timed_out")) for item in primitives)
    if action == "move_forward":
        target = sum(abs(float(item.get("target", 0.0))) for item in primitives)
        measured = sum(float(item.get("measured_forward_m", 0.0)) for item in primitives)
        error = abs(target - measured)
        error_scale = max(0.05, 0.25 * target)
    else:
        target = sum(abs(float(item.get("target", 0.0))) for item in primitives)
        measured = sum(abs(float(item.get("measured_yaw_rad", 0.0))) for item in primitives)
        error = abs(target - measured)
        error_scale = max(math.radians(5.0), 0.25 * target)

    execution = 0.25 * clamp(1.0 - error / error_scale, -1.0, 1.0)
    timeout = -2.0 if timed_out else 0.0
    step_cost = -0.02 * len(primitives)
    components = {
        "execution": round(execution, 6),
        "timeout": timeout,
        "step_cost": round(step_cost, 6),
    }
    return round(sum(components.values()), 6), components


def build_rl_transitions(run_history: List[Dict], episode_id: str, episode_outcome: str) -> List[Dict]:
    """Convert rollout records into strict (s, a, r, s', done) rows.

    A run is RL-eligible only when every state has all ten candidate scores and
    terminal success/failure has been labeled.  This prevents SDK execution
    accuracy from being mistaken for navigation reward.
    """

    decision_records = []
    for record in run_history:
        action_id = parsed_action_to_id(record.get("parsed_action", {}))
        state_vector = candidate_scores_to_state(record.get("candidate_scores") or [])
        is_stop = action_id == 0
        was_executed = is_stop or bool(record.get("primitive_results"))
        if action_id is None or not was_executed:
            continue
        decision_records.append((record, action_id, state_vector))

    transitions: List[Dict] = []
    outcome_is_valid = episode_outcome in {"success", "failure"}
    for index, (record, action_id, state_vector) in enumerate(decision_records):
        done = bool(record.get("done", False))
        next_state = None
        if not done and index + 1 < len(decision_records):
            next_state = decision_records[index + 1][2]

        reward, components = record_execution_reward(record)
        if done and outcome_is_valid:
            terminal_reward = 5.0 if episode_outcome == "success" else -5.0
            components["terminal_outcome"] = terminal_reward
            reward = round(reward + terminal_reward, 6)
        else:
            components["terminal_outcome"] = 0.0

        rl_eligible = (
            outcome_is_valid
            and state_vector_is_valid(state_vector)
            and (done or state_vector_is_valid(next_state))
        )
        transitions.append(
            {
                "schema_version": "realnav_online_transition_v1",
                "episode_id": episode_id,
                "policy_version": record.get("policy_version"),
                "macro_step": record.get("macro_step"),
                "instruction": record.get("instruction"),
                "state_feature_schema": "candidate_probability_v1",
                "state_vector": state_vector,
                "action_id": action_id,
                "action_text": record.get("predicted_text"),
                "parsed_action": record.get("parsed_action"),
                "reward": reward,
                "reward_components": components,
                "next_state_vector": next_state,
                "done": done,
                "terminal_reason": record.get("terminal_reason"),
                "episode_outcome": episode_outcome,
                "rl_eligible": rl_eligible,
                "reward_source": "sdk_pose_execution_plus_human_terminal_outcome",
                "controls_robot": record.get("executed_policy") == "navila_generation",
                "shadow_decision": record.get("shadow_decision"),
            }
        )
    return transitions


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

