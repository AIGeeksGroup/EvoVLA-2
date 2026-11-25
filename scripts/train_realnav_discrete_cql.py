"""Train a conservative discrete Q ensemble from Go2 online-rollout JSONL.

The input is produced by ``navila_real_infer_client_zh_dog.py``.  Only rows
marked ``rl_eligible=true`` are accepted, preventing unlabeled real-robot runs
from being treated as valid navigation rewards.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn.functional as F

from evaluation.real_navila.realnav_actions import NUM_REALNAV_ACTIONS, state_vector_is_valid
from evaluation.real_navila.realnav_q import CHECKPOINT_SCHEMA, DiscreteQNetwork


def iter_jsonl(paths: Iterable[Path]) -> Iterable[Dict]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc


def load_rows(paths: Sequence[Path]) -> List[Dict]:
    rows: List[Dict] = []
    for row in iter_jsonl(paths):
        if not row.get("rl_eligible", False):
            continue
        state = row.get("state_vector")
        next_state = row.get("next_state_vector")
        done = bool(row.get("done", False))
        if not state_vector_is_valid(state):
            continue
        if not done and not state_vector_is_valid(next_state):
            continue
        action_id = int(row.get("action_id", -1))
        if action_id < 0 or action_id >= NUM_REALNAV_ACTIONS:
            continue
        if not isinstance(row.get("reward"), (int, float)):
            continue
        rows.append(row)
    return rows


def tensorize(rows: Sequence[Dict], device: torch.device) -> Dict[str, torch.Tensor]:
    zero_state = [0.0] * NUM_REALNAV_ACTIONS
    return {
        "state": torch.tensor([row["state_vector"] for row in rows], dtype=torch.float32, device=device),
        "action": torch.tensor([row["action_id"] for row in rows], dtype=torch.long, device=device),
        "reward": torch.tensor([row["reward"] for row in rows], dtype=torch.float32, device=device),
        "next_state": torch.tensor(
            [row.get("next_state_vector") or zero_state for row in rows], dtype=torch.float32, device=device
        ),
        "done": torch.tensor([float(bool(row.get("done", False))) for row in rows], dtype=torch.float32, device=device),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train conservative Q ensemble for discrete NaVILA actions")
    parser.add_argument("transitions", type=Path, nargs="+", help="One or more rl_transitions.jsonl files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--cql-alpha", type=float, default=0.5)
    parser.add_argument("--target-tau", type=float, default=0.01)
    parser.add_argument("--min-transitions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    rows = load_rows([path.expanduser().resolve() for path in args.transitions])
    if len(rows) < args.min_transitions:
        raise ValueError(
            f"Only {len(rows)} RL-eligible transitions found; require at least {args.min_transitions}. "
            "Collect candidate scores and label each episode outcome before training."
        )
    data = tensorize(rows, device)

    networks = [DiscreteQNetwork(hidden_dim=args.hidden_dim).to(device) for _ in range(args.ensemble_size)]
    targets = [DiscreteQNetwork(hidden_dim=args.hidden_dim).to(device) for _ in range(args.ensemble_size)]
    for target, network in zip(targets, networks):
        target.load_state_dict(network.state_dict())
        target.eval()
    optimizers = [torch.optim.AdamW(network.parameters(), lr=args.learning_rate) for network in networks]

    count = len(rows)
    last_metrics: Dict[str, float] = {}
    for step in range(1, args.steps + 1):
        indices = torch.randint(0, count, (min(args.batch_size, count),), device=device)
        state = data["state"][indices]
        action = data["action"][indices]
        reward = data["reward"][indices]
        next_state = data["next_state"][indices]
        done = data["done"][indices]

        with torch.no_grad():
            online_next = torch.stack([network(next_state) for network in networks], dim=0).mean(dim=0)
            next_action = online_next.argmax(dim=-1, keepdim=True)
            target_next = torch.stack([target(next_state) for target in targets], dim=0)
            conservative_next = target_next.min(dim=0).values.gather(1, next_action).squeeze(1)
            td_target = reward + args.gamma * (1.0 - done) * conservative_next

        td_values: List[float] = []
        cql_values: List[float] = []
        for network, optimizer in zip(networks, optimizers):
            q_all = network(state)
            q_data = q_all.gather(1, action.unsqueeze(1)).squeeze(1)
            td_loss = F.smooth_l1_loss(q_data, td_target)
            cql_loss = (torch.logsumexp(q_all, dim=1) - q_data).mean()
            loss = td_loss + args.cql_alpha * cql_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
            td_values.append(float(td_loss.detach().cpu()))
            cql_values.append(float(cql_loss.detach().cpu()))

        with torch.no_grad():
            for target, network in zip(targets, networks):
                for target_param, param in zip(target.parameters(), network.parameters()):
                    target_param.mul_(1.0 - args.target_tau).add_(param, alpha=args.target_tau)

        last_metrics = {
            "step": step,
            "td_loss": sum(td_values) / len(td_values),
            "cql_loss": sum(cql_values) / len(cql_values),
        }
        if step == 1 or step % 500 == 0 or step == args.steps:
            print(json.dumps(last_metrics))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "schema_version": CHECKPOINT_SCHEMA,
        "state_feature_schema": "candidate_probability_v1",
        "state_dim": NUM_REALNAV_ACTIONS,
        "hidden_dim": args.hidden_dim,
        "ensemble_size": args.ensemble_size,
        "ensemble_state_dicts": [network.cpu().state_dict() for network in networks],
        "num_transitions": len(rows),
        "source_files": [str(path.expanduser().resolve()) for path in args.transitions],
        "train_args": vars(args) | {"output": str(args.output), "transitions": [str(path) for path in args.transitions]},
        "last_metrics": last_metrics,
    }
    torch.save(checkpoint, args.output)
    print(f"Saved critic checkpoint to {args.output} ({len(rows)} transitions)")


if __name__ == "__main__":
    main()

