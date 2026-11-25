"""Canonical discrete action space for NaVILA Go2 navigation.

The Unitree SportClient accepts continuous body velocities.  NaVILA does not
control those velocities or individual joints directly: it selects one of the
ten macro actions below, and the robot-side pose controller executes the macro
action with continuous velocity commands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


@dataclass(frozen=True)
class RealNavAction:
    action_id: int
    text: str
    kind: str
    value: float


REALNAV_ACTIONS: Sequence[RealNavAction] = (
    RealNavAction(0, "I think I should stop because I have finished the instruction.", "stop", 0.0),
    RealNavAction(1, "The next action is move forward 25 cm.", "move_forward", 0.25),
    RealNavAction(2, "The next action is move forward 50 cm.", "move_forward", 0.50),
    RealNavAction(3, "The next action is move forward 75 cm.", "move_forward", 0.75),
    RealNavAction(4, "The next action is turn left 15 degree.", "turn_left", 15.0),
    RealNavAction(5, "The next action is turn left 30 degree.", "turn_left", 30.0),
    RealNavAction(6, "The next action is turn left 45 degree.", "turn_left", 45.0),
    RealNavAction(7, "The next action is turn right 15 degree.", "turn_right", 15.0),
    RealNavAction(8, "The next action is turn right 30 degree.", "turn_right", 30.0),
    RealNavAction(9, "The next action is turn right 45 degree.", "turn_right", 45.0),
)

NUM_REALNAV_ACTIONS = len(REALNAV_ACTIONS)
ALLOWED_ACTION_TEXTS = tuple(action.text for action in REALNAV_ACTIONS)
ACTION_BY_ID = {action.action_id: action for action in REALNAV_ACTIONS}
ACTION_ID_BY_TEXT = {action.text: action.action_id for action in REALNAV_ACTIONS}


def parsed_action_to_id(parsed: Mapping[str, Any], tolerance: float = 1e-3) -> Optional[int]:
    kind = str(parsed.get("action", ""))
    if kind == "stop":
        return 0
    if kind == "move_forward":
        value = float(parsed.get("meters", 0.0))
    elif kind in {"turn_left", "turn_right"}:
        value = abs(float(parsed.get("degrees", 0.0)))
    else:
        return None

    candidates = [action for action in REALNAV_ACTIONS if action.kind == kind]
    if not candidates:
        return None
    closest = min(candidates, key=lambda action: abs(action.value - value))
    return closest.action_id if abs(closest.value - value) <= tolerance else None


def action_id_to_parsed(action_id: int) -> Dict[str, Any]:
    action = ACTION_BY_ID[int(action_id)]
    if action.kind == "stop":
        return {"action": "stop"}
    if action.kind == "move_forward":
        return {"action": action.kind, "meters": action.value}
    return {"action": action.kind, "degrees": action.value}


def candidate_scores_to_state(candidate_scores: Iterable[Mapping[str, Any]]) -> Optional[List[float]]:
    """Return a fixed-order 10-D policy-probability state vector.

    New responses provide ``action_id`` and ``probability``.  The fallback path
    also accepts old records containing only text and mean loss.  Incomplete
    vectors return None so they cannot silently enter RL training.
    """

    rows = list(candidate_scores)
    if not rows:
        return None

    probabilities: Dict[int, float] = {}
    energies: Dict[int, float] = {}
    for row in rows:
        action_id = row.get("action_id")
        if action_id is None:
            action_id = ACTION_ID_BY_TEXT.get(str(row.get("text", "")))
        if action_id is None or int(action_id) not in ACTION_BY_ID:
            continue
        action_id = int(action_id)
        if row.get("probability") is not None:
            probabilities[action_id] = float(row["probability"])
        else:
            loss = row.get("mean_nll", row.get("loss"))
            if loss is not None:
                energies[action_id] = -float(loss)

    if len(probabilities) == NUM_REALNAV_ACTIONS:
        values = [max(0.0, probabilities[index]) for index in range(NUM_REALNAV_ACTIONS)]
        total = sum(values)
        return [value / total for value in values] if total > 0.0 else None

    if len(energies) != NUM_REALNAV_ACTIONS:
        return None
    maximum = max(energies.values())
    unnormalized = [math.exp(energies[index] - maximum) for index in range(NUM_REALNAV_ACTIONS)]
    total = sum(unnormalized)
    return [value / total for value in unnormalized]


def state_vector_is_valid(vector: Optional[Sequence[float]]) -> bool:
    if vector is None or len(vector) != NUM_REALNAV_ACTIONS:
        return False
    return all(math.isfinite(float(value)) and float(value) >= 0.0 for value in vector)

