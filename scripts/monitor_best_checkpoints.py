#!/usr/bin/env python3
"""Keep the best N completed checkpoints for an ongoing NaVILA training run.

This script is intentionally conservative:
  - it never touches tmp-checkpoint-* directories;
  - it only ranks completed checkpoint-{step} directories;
  - it uses the training log loss as the score when no eval metric exists;
  - it writes a JSON state file on every pass for easy inspection.

Default scoring is the loss logged at the exact checkpoint step.  If the loss is
noisy, use --score-mode window_mean to rank by the mean loss over the previous
--save-steps training steps.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


LOSS_RE = re.compile(
    r"\{'loss':\s*([0-9eE+\-.]+),\s*'learning_rate':\s*([0-9eE+\-.]+),\s*'epoch':\s*([0-9eE+\-.]+)\}"
)
CKPT_RE = re.compile(r"^checkpoint-(\d+)$")

STOP = False


def _handle_signal(signum, frame):  # noqa: ARG001
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


@dataclass
class LossPoint:
    step: int
    loss: float
    learning_rate: float
    epoch: float


@dataclass
class CheckpointInfo:
    name: str
    path: str
    step: int
    score: Optional[float]
    score_mode: str
    mtime: float
    complete: bool
    kept: bool = False
    deleted: bool = False
    reason: str = ""


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(log_path: Path, message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_losses(train_log: Path) -> List[LossPoint]:
    if not train_log.exists():
        return []
    text = train_log.read_text(encoding="utf-8", errors="ignore")
    points: List[LossPoint] = []
    for idx, match in enumerate(LOSS_RE.finditer(text), start=1):
        points.append(
            LossPoint(
                step=idx,
                loss=float(match.group(1)),
                learning_rate=float(match.group(2)),
                epoch=float(match.group(3)),
            )
        )
    return points


def checkpoint_dirs(ckpt_dir: Path) -> List[Tuple[int, Path]]:
    if not ckpt_dir.exists():
        return []
    out: List[Tuple[int, Path]] = []
    for child in ckpt_dir.iterdir():
        if not child.is_dir():
            continue
        match = CKPT_RE.match(child.name)
        if match:
            out.append((int(match.group(1)), child))
    out.sort(key=lambda item: item[0])
    return out


def is_complete_checkpoint(path: Path) -> bool:
    # Resume-capable checkpoints have trainer_state.json.  Model-only NaVILA
    # checkpoints intentionally remove it and instead write a completion marker.
    has_state = (path / "trainer_state.json").exists() or (path / ".model_only_complete.json").exists()
    has_model = (path / "llm").exists() or (path / "mm_projector").exists() or (path / "vision_tower").exists()
    return has_state and has_model


def score_checkpoint(
    step: int,
    losses_by_step: Dict[int, LossPoint],
    score_mode: str,
    save_steps: int,
) -> Optional[float]:
    if score_mode == "checkpoint_loss":
        point = losses_by_step.get(step)
        return None if point is None else point.loss

    if score_mode == "window_mean":
        start = max(1, step - save_steps + 1)
        window = [losses_by_step[i].loss for i in range(start, step + 1) if i in losses_by_step]
        if not window:
            return None
        return sum(window) / len(window)

    raise ValueError(f"Unsupported score mode: {score_mode}")


def get_wandb_info(train_log: Path) -> Dict[str, str]:
    info: Dict[str, str] = {}
    if not train_log.exists():
        return info
    text = train_log.read_text(encoding="utf-8", errors="ignore")
    project_match = re.search(r"View project at (https?://\S+)", text)
    run_match = re.search(r"View run at (https?://\S+)", text)
    local_match = re.search(r"Run data is saved locally in (\S+)", text)
    if project_match:
        info["project_url"] = project_match.group(1)
    if run_match:
        info["run_url"] = run_match.group(1)
    if local_match:
        info["local_dir"] = local_match.group(1)
    return info


def disk_info(path: Path) -> Dict[str, int]:
    usage = shutil.disk_usage(path if path.exists() else path.parent)
    return {"total": usage.total, "used": usage.used, "free": usage.free}


def bytes_to_gib(value: int) -> float:
    return round(value / (1024**3), 2)


def write_state(
    state_path: Path,
    *,
    train_log: Path,
    ckpt_dir: Path,
    losses: List[LossPoint],
    checkpoints: Iterable[CheckpointInfo],
    wandb: Dict[str, str],
    keep: int,
    score_mode: str,
    dry_run: bool,
) -> None:
    disk = disk_info(ckpt_dir)
    payload = {
        "time": now(),
        "train_log": str(train_log),
        "checkpoint_dir": str(ckpt_dir),
        "keep": keep,
        "score_mode": score_mode,
        "dry_run": dry_run,
        "num_losses": len(losses),
        "latest_loss": asdict(losses[-1]) if losses else None,
        "wandb": wandb,
        "disk_gib": {k: bytes_to_gib(v) for k, v in disk.items()},
        "checkpoints": [asdict(c) for c in checkpoints],
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(state_path)


def run_once(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.ckpt_dir).resolve()
    train_log = Path(args.train_log).resolve()
    monitor_log = Path(args.monitor_log).resolve()
    state_path = Path(args.state_path).resolve()

    losses = parse_losses(train_log)
    if not losses:
        log_line(monitor_log, f"No parsable loss found in {train_log}; skip checkpoint deletion.")
        write_state(
            state_path,
            train_log=train_log,
            ckpt_dir=ckpt_dir,
            losses=losses,
            checkpoints=[],
            wandb=get_wandb_info(train_log),
            keep=args.keep,
            score_mode=args.score_mode,
            dry_run=args.dry_run,
        )
        return

    losses_by_step = {point.step: point for point in losses}
    infos: List[CheckpointInfo] = []
    for step, path in checkpoint_dirs(ckpt_dir):
        complete = is_complete_checkpoint(path)
        score = score_checkpoint(step, losses_by_step, args.score_mode, args.save_steps) if complete else None
        infos.append(
            CheckpointInfo(
                name=path.name,
                path=str(path),
                step=step,
                score=score,
                score_mode=args.score_mode,
                mtime=path.stat().st_mtime,
                complete=complete,
                reason="" if complete else "incomplete_or_missing_trainer_state",
            )
        )

    complete_infos = [info for info in infos if info.complete]
    scored = [info for info in complete_infos if info.score is not None]
    unscored = [info for info in complete_infos if info.score is None]

    if len(scored) < len(complete_infos):
        missing = ", ".join(info.name for info in unscored)
        log_line(monitor_log, f"Some checkpoints have no score yet and will be ranked last: {missing}")

    # Lower score is better.  For ties, prefer later checkpoints.
    ranked = sorted(
        complete_infos,
        key=lambda info: (float("inf") if info.score is None else info.score, -info.step),
    )
    scored_ranked = [info for info in ranked if info.score is not None]
    keep_names = {info.name for info in scored_ranked[: args.keep]}
    # A checkpoint may become visible just before its matching loss line is
    # flushed.  Keep all unscored checkpoints until a later pass can rank them.
    keep_names.update(info.name for info in unscored)

    deleted: List[str] = []
    kept: List[str] = []
    for info in infos:
        if not info.complete:
            continue
        if info.name in keep_names:
            info.kept = True
            kept.append(f"{info.name}(score={info.score})")
        elif info.score is not None:
            info.deleted = True
            info.reason = f"not_in_best_{args.keep}"
            deleted.append(f"{info.name}(score={info.score})")
            if not args.dry_run:
                shutil.rmtree(info.path, ignore_errors=False)

    best_kept = [info for info in scored_ranked[: args.keep] if info.name in keep_names]
    for rank_index, info in enumerate(best_kept, start=1):
        link_path = ckpt_dir / f"best_model_{rank_index}"
        if link_path.exists() or link_path.is_symlink():
            if not link_path.is_symlink():
                raise RuntimeError(f"Refusing to replace non-symlink best-model path: {link_path}")
            link_path.unlink()
        link_path.symlink_to(info.name)

    if args.set_final_model_to_best and best_kept:
        final_link = ckpt_dir / "final_model"
        if final_link.exists() or final_link.is_symlink():
            if not final_link.is_symlink():
                raise RuntimeError(f"Refusing to replace non-symlink final-model path: {final_link}")
            final_link.unlink()
        final_link.symlink_to(best_kept[0].name)

    write_state(
        state_path,
        train_log=train_log,
        ckpt_dir=ckpt_dir,
        losses=losses,
        checkpoints=infos,
        wandb=get_wandb_info(train_log),
        keep=args.keep,
        score_mode=args.score_mode,
        dry_run=args.dry_run,
    )

    latest = losses[-1]
    disk = disk_info(ckpt_dir)
    log_line(
        monitor_log,
        "latest_step={step} latest_loss={loss:.6g} ckpts={num} kept=[{kept}] deleted=[{deleted}] free={free}GiB".format(
            step=latest.step,
            loss=latest.loss,
            num=len(complete_infos),
            kept=", ".join(kept) if kept else "-",
            deleted=", ".join(deleted) if deleted else "-",
            free=bytes_to_gib(disk["free"]),
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--train-log", required=True)
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--score-mode", choices=["checkpoint_loss", "window_mean"], default="checkpoint_loss")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--set-final-model-to-best", action="store_true")
    parser.add_argument("--monitor-log", required=True)
    parser.add_argument("--state-path", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.keep < 1:
        raise SystemExit("--keep must be >= 1")

    while not STOP:
        try:
            run_once(args)
        except Exception as exc:  # noqa: BLE001
            log_line(Path(args.monitor_log).resolve(), f"ERROR: {exc!r}")
            if args.once:
                raise
        if args.once:
            break
        for _ in range(max(1, args.poll_seconds)):
            if STOP:
                break
            time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
