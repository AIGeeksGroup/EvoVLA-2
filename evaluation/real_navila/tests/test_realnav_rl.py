import unittest

from evaluation.real_navila.realnav_actions import (
    ALLOWED_ACTION_TEXTS,
    action_id_to_parsed,
    candidate_scores_to_state,
    parsed_action_to_id,
)
from evaluation.real_navila.realnav_q import build_shadow_decision
from evaluation.real_navila.realnav_transitions import build_rl_transitions


class RealNavActionTest(unittest.TestCase):
    def test_action_round_trip(self):
        for action_id in range(10):
            self.assertEqual(parsed_action_to_id(action_id_to_parsed(action_id)), action_id)

    def test_candidate_scores_have_fixed_order(self):
        rows = [
            {"action_id": action_id, "text": text, "mean_nll": float(10 - action_id)}
            for action_id, text in enumerate(ALLOWED_ACTION_TEXTS)
        ]
        state = candidate_scores_to_state(reversed(rows))
        self.assertIsNotNone(state)
        self.assertEqual(len(state), 10)
        self.assertAlmostEqual(sum(state), 1.0, places=6)
        self.assertEqual(max(range(10), key=lambda index: state[index]), 9)

    def test_incomplete_candidates_are_rejected(self):
        self.assertIsNone(candidate_scores_to_state([{"action_id": 1, "mean_nll": 1.0}]))

    def test_shadow_is_non_actuating(self):
        policy = [0.01] * 10
        policy[1] = 0.91
        decision = build_shadow_decision(
            policy,
            q_mean=[0.0] * 10,
            q_std=[0.0] * 10,
            beta=0.5,
            uncertainty_penalty=1.0,
            min_policy_probability=0.02,
        )
        self.assertEqual(decision["selected_action_id"], 1)
        self.assertFalse(decision["controls_robot"])

    def test_transition_chain_requires_terminal_label(self):
        scores = [
            {"action_id": action_id, "text": text, "probability": 0.1}
            for action_id, text in enumerate(ALLOWED_ACTION_TEXTS)
        ]
        history = [
            {
                "macro_step": 0,
                "policy_version": "test",
                "instruction": "reach target",
                "predicted_text": ALLOWED_ACTION_TEXTS[1],
                "parsed_action": {"action": "move_forward", "meters": 0.25},
                "candidate_scores": scores,
                "primitive_results": [
                    {"target": 0.25, "measured_forward_m": 0.24, "measured_yaw_rad": 0.0, "timed_out": False}
                ],
                "done": False,
                "executed_policy": "navila_generation",
            },
            {
                "macro_step": 1,
                "policy_version": "test",
                "instruction": "reach target",
                "predicted_text": ALLOWED_ACTION_TEXTS[0],
                "parsed_action": {"action": "stop"},
                "candidate_scores": scores,
                "primitive_results": [],
                "done": True,
                "terminal_reason": "model_stop",
                "executed_policy": "navila_generation",
            },
        ]
        unknown = build_rl_transitions(history, "episode", "unknown")
        self.assertFalse(any(row["rl_eligible"] for row in unknown))
        success = build_rl_transitions(history, "episode", "success")
        self.assertEqual(len(success), 2)
        self.assertTrue(all(row["rl_eligible"] for row in success))
        self.assertIsNotNone(success[0]["next_state_vector"])
        self.assertGreaterEqual(success[-1]["reward"], 5.0)


if __name__ == "__main__":
    unittest.main()
