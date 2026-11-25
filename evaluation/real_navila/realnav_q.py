"""Small discrete Q ensemble used to shadow NaVILA decisions.

This module intentionally contains no robot actuation path.  A checkpoint can
be loaded by the inference service to report a shadow action; the real-robot
client continues to execute the frozen NaVILA action until explicit promotion
logic and safety validation are added.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from torch import nn

from evaluation.real_navila.realnav_actions import ACTION_BY_ID, NUM_REALNAV_ACTIONS


CHECKPOINT_SCHEMA = "realnav_discrete_cql_v1"


class DiscreteQNetwork(nn.Module):
    def __init__(self, state_dim: int = NUM_REALNAV_ACTIONS, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, NUM_REALNAV_ACTIONS),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


def load_q_ensemble(path: str | Path, device: torch.device | str = "cpu") -> Tuple[List[DiscreteQNetwork], Dict[str, Any]]:
    checkpoint = torch.load(Path(path).expanduser(), map_location=device)
    if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError(f"Unsupported critic checkpoint schema: {checkpoint.get('schema_version')!r}")
    state_dim = int(checkpoint.get("state_dim", NUM_REALNAV_ACTIONS))
    hidden_dim = int(checkpoint.get("hidden_dim", 128))
    if state_dim != NUM_REALNAV_ACTIONS:
        raise ValueError(f"Expected {NUM_REALNAV_ACTIONS}-D candidate policy state, got {state_dim}")

    networks: List[DiscreteQNetwork] = []
    for state_dict in checkpoint["ensemble_state_dicts"]:
        network = DiscreteQNetwork(state_dim=state_dim, hidden_dim=hidden_dim).to(device)
        network.load_state_dict(state_dict)
        network.eval()
        networks.append(network)
    if not networks:
        raise ValueError("Critic checkpoint contains no ensemble members")
    return networks, checkpoint


@torch.inference_mode()
def evaluate_q_ensemble(networks: Iterable[DiscreteQNetwork], state: Sequence[float], device: torch.device | str) -> Tuple[List[float], List[float]]:
    state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    predictions = torch.stack([network(state_tensor)[0] for network in networks], dim=0)
    return predictions.mean(dim=0).cpu().tolist(), predictions.std(dim=0, unbiased=False).cpu().tolist()


def build_shadow_decision(
    policy_probabilities: Sequence[float],
    q_mean: Sequence[float],
    q_std: Sequence[float],
    beta: float,
    uncertainty_penalty: float,
    min_policy_probability: float,
) -> Dict[str, Any]:
    if not (len(policy_probabilities) == len(q_mean) == len(q_std) == NUM_REALNAV_ACTIONS):
        raise ValueError("Policy and Q vectors must all match the 10-action vocabulary")

    combined: List[float] = []
    eligible: List[bool] = []
    for probability, mean_value, std_value in zip(policy_probabilities, q_mean, q_std):
        probability = max(float(probability), 1e-12)
        is_eligible = probability >= min_policy_probability
        eligible.append(is_eligible)
        score = torch.log(torch.tensor(probability)).item() + beta * float(mean_value) - uncertainty_penalty * float(std_value)
        combined.append(score if is_eligible else float("-inf"))

    base_action_id = max(range(NUM_REALNAV_ACTIONS), key=lambda index: policy_probabilities[index])
    if not any(eligible):
        selected_action_id = base_action_id
    else:
        selected_action_id = max(range(NUM_REALNAV_ACTIONS), key=lambda index: combined[index])
    selected = ACTION_BY_ID[selected_action_id]
    return {
        "mode": "shadow",
        "base_closed_set_action_id": base_action_id,
        "base_closed_set_action_text": ACTION_BY_ID[base_action_id].text,
        "selected_action_id": selected_action_id,
        "selected_action_text": selected.text,
        "q_mean": [round(float(value), 6) for value in q_mean],
        "q_std": [round(float(value), 6) for value in q_std],
        "combined_score": [None if value == float("-inf") else round(float(value), 6) for value in combined],
        "eligible": eligible,
        "controls_robot": False,
    }

