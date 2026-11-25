"""Offline websocket replay client for the Go2 NaVILA real-robot stack.

This script does not import the Unitree SDK. It replays dataset observations
through the same websocket request shape used by navila_real_infer_client_zh_dog:
obs_0..obs_7 PNG images, an instruction string, and request metadata.
"""

import argparse
import asyncio
import base64
import inspect
import io
import json
import logging
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import websockets
from PIL import Image


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("navila_replay_client_dog")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ANNOTATIONS = (
    REPO_ROOT / "dataset" / "data_dog" / "NaVILA-RealNav-Dog-Marked-Plus0629" / "annotations.json"
)


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def image_to_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def parse_action_text(text: str) -> Dict[str, Any]:
    s = normalize_text(text)

    stop_phrases = [
        "i think i should stop",
        "the next action is stop",
        "the next action: stop",
    ]
    if any(phrase in s for phrase in stop_phrases) or s == "stop":
        return {"action": "stop"}

    left_match = re.search(r"turn\s+left\s+([0-9]*\.?[0-9]+)", s)
    if left_match:
        return {"action": "turn_left", "degrees": float(left_match.group(1))}

    right_match = re.search(r"turn\s+right\s+([0-9]*\.?[0-9]+)", s)
    if right_match:
        return {"action": "turn_right", "degrees": float(right_match.group(1))}

    forward_match = re.search(r"move\s+forward\s+([0-9]*\.?[0-9]+)\s*(meters?|meter|m|cm)", s)
    if forward_match:
        value = float(forward_match.group(1))
        unit = forward_match.group(2)
        meters = value / 100.0 if unit == "cm" else value
        return {"action": "move_forward", "meters": meters}

    if "turn left" in s:
        return {"action": "turn_left", "degrees": 15.0}
    if "turn right" in s:
        return {"action": "turn_right", "degrees": 15.0}
    if "move forward" in s:
        return {"action": "move_forward", "meters": 0.25}
    return {"action": "unknown", "raw": text}


def action_signature(parsed: Dict[str, Any]) -> Tuple[Any, ...]:
    action = parsed.get("action")
    if action == "move_forward":
        return (action, round(float(parsed.get("meters", 0.0)), 2))
    if action in {"turn_left", "turn_right"}:
        return (action, round(float(parsed.get("degrees", 0.0))))
    return (action,)


def action_atomic_units(parsed: Dict[str, Any]) -> Tuple[str, int] | None:
    """Convert one NaVILA macro action to its 25 cm / 15 degree units."""
    action = str(parsed.get("action", ""))
    if action == "move_forward":
        raw_units = float(parsed.get("meters", 0.0)) / 0.25
    elif action in {"turn_left", "turn_right"}:
        raw_units = float(parsed.get("degrees", 0.0)) / 15.0
    elif action == "stop":
        return (action, 1)
    else:
        return None

    units = int(round(raw_units))
    if units < 1 or abs(raw_units - units) > 1e-3:
        return None
    return (action, units)


def match_equivalent_gt_prefix(
    predicted: Dict[str, Any],
    records: Sequence[Dict[str, Any]],
    trajectory_indices: Sequence[int],
    start_position: int,
) -> Tuple[bool, List[int]]:
    """Match one predicted macro against consecutive same-direction GT actions.

    This deliberately supports only the direction requested by a valid offline
    rollout: a longer prediction may consume multiple following GT actions
    (50 cm == 25 cm + 25 cm).  A shorter prediction cannot consume part of a
    larger GT macro because the dataset has no observation at that intermediate
    physical state.
    """
    predicted_units = action_atomic_units(predicted)
    if predicted_units is None:
        return False, []

    predicted_action, predicted_count = predicted_units
    current_index = trajectory_indices[start_position]
    current_expected = parse_action_text(records[current_index].get("a", ""))
    if predicted_action == "stop":
        return action_signature(current_expected) == ("stop",), [current_index]

    consumed: List[int] = []
    accumulated = 0
    for annotation_index in trajectory_indices[start_position:]:
        expected = action_atomic_units(parse_action_text(records[annotation_index].get("a", "")))
        if expected is None or expected[0] != predicted_action:
            break
        accumulated += expected[1]
        consumed.append(annotation_index)
        if accumulated == predicted_count:
            return True, consumed
        if accumulated > predicted_count:
            break
    return False, consumed


def read_symlink_target(path: Path) -> Path | None:
    if not path.is_symlink():
        return None
    target = Path(os.readlink(path))
    if not target.is_absolute():
        target = path.parent / target
    return target


def fixed_path_candidates(path: Path) -> Iterable[Path]:
    yield path
    target = read_symlink_target(path)
    if target is not None:
        yield target
        target_str = str(target)
        replacements = [
            ("/navila/data_dog/", "/navila/dataset/data_dog/"),
            ("/navila/dataset/data_dog/data_dog/", "/navila/dataset/data_dog/"),
        ]
        for old, new in replacements:
            if old in target_str:
                yield Path(target_str.replace(old, new))


def resolve_annotation_frame(annotations_path: Path, rel_path: str) -> Path:
    rel = Path(rel_path)
    dataset_root = annotations_path.parent
    candidates = [
        dataset_root / "train" / rel,
        dataset_root / rel,
        REPO_ROOT / rel,
        REPO_ROOT / "dataset" / "data_dog" / rel,
    ]
    for candidate in candidates:
        for fixed in fixed_path_candidates(candidate):
            if fixed.exists():
                return fixed.resolve()
    checked = [str(item) for candidate in candidates for item in fixed_path_candidates(candidate)]
    raise FileNotFoundError(f"Cannot resolve frame {rel_path!r}. Checked: {checked[:8]}")


def load_record_images(annotations_path: Path, record: Dict[str, Any]) -> Tuple[List[Image.Image], List[str]]:
    images: List[Image.Image] = []
    resolved_paths: List[str] = []
    for rel_path in record.get("frames", []):
        frame_path = resolve_annotation_frame(annotations_path, rel_path)
        images.append(Image.open(frame_path).convert("RGB"))
        resolved_paths.append(str(frame_path))
    if not images:
        raise ValueError("Annotation record contains no frames")
    return images, resolved_paths


def uniform_navila_history(keyframes: Sequence[Image.Image], num_video_frames: int) -> Tuple[List[Image.Image], List[int]]:
    if not keyframes:
        raise ValueError("No keyframes available")
    if num_video_frames < 1:
        raise ValueError("num_video_frames must be positive")
    if num_video_frames == 1:
        return [keyframes[-1]], [len(keyframes) - 1]

    if len(keyframes) < num_video_frames:
        padding = num_video_frames - len(keyframes)
        black = Image.new("RGB", keyframes[-1].size, (0, 0, 0))
        return [black.copy() for _ in range(padding)] + list(keyframes), [-1] * padding + list(range(len(keyframes)))

    history_slots = num_video_frames - 1
    latest_index = len(keyframes) - 1
    sampled_indices = [int(slot * latest_index / history_slots) for slot in range(history_slots)]
    sampled_indices.append(latest_index)
    return [keyframes[index] for index in sampled_indices], sampled_indices


def build_model_frames(
    images: Sequence[Image.Image],
    num_video_frames: int,
    history_mode: str,
) -> Tuple[List[Image.Image], List[int]]:
    if history_mode == "annotation":
        return uniform_navila_history(images, num_video_frames)

    current = images[-1]
    if history_mode == "current-only":
        padding = max(0, num_video_frames - 1)
        black = Image.new("RGB", current.size, (0, 0, 0))
        return [black.copy() for _ in range(padding)] + [current], [-1] * padding + [len(images) - 1]

    if history_mode == "repeat-current":
        return [current.copy() for _ in range(num_video_frames)], [len(images) - 1] * num_video_frames

    raise ValueError(f"Unknown history mode: {history_mode}")


def ws_connect(server_url: str, timeout_s: float):
    kwargs = {
        "ping_interval": None,
        "max_size": None,
        "open_timeout": timeout_s,
    }
    # `proxy` became an explicit argument in newer websockets releases. In
    # websockets 12 it is swallowed by **kwargs and fails later inside
    # BaseEventLoop.create_connection(), beyond the reach of a local try/except.
    if "proxy" in inspect.signature(websockets.connect).parameters:
        kwargs["proxy"] = None
    return websockets.connect(server_url, **kwargs)


async def ws_ping(server_url: str, timeout_s: float) -> Dict[str, Any]:
    async with ws_connect(server_url, timeout_s) as websocket:
        await websocket.send(json.dumps({"type": "ping", "timestamp": datetime.now().isoformat()}))
        response_raw = await asyncio.wait_for(websocket.recv(), timeout=timeout_s)
    return json.loads(response_raw)


async def ws_infer(
    server_url: str,
    frames: Sequence[Image.Image],
    instruction: str,
    timeout_s: float,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    request: Dict[str, Any] = {
        "type": "inference_request",
        "timestamp": datetime.now().isoformat(),
        "instruction": instruction,
        "meta": meta,
    }
    for index, image in enumerate(frames):
        request[f"obs_{index}"] = image_to_b64(image)

    started = time.monotonic()
    async with ws_connect(server_url, timeout_s) as websocket:
        await websocket.send(json.dumps(request, ensure_ascii=False))
        response_raw = await asyncio.wait_for(websocket.recv(), timeout=timeout_s)
    response = json.loads(response_raw)
    response["_client_latency_s"] = time.monotonic() - started
    return response


def parse_indices(text: str) -> List[int]:
    indices: List[int] = []
    if not text.strip():
        return indices
    for chunk in text.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            step = 1 if end >= start else -1
            indices.extend(range(start, end + step, step))
        else:
            indices.append(int(part))
    return indices


def task_key(record: Dict[str, Any]) -> Tuple[str, str]:
    meta = record.get("meta") or {}
    start = str(meta.get("segment_start_label") or "").strip()
    end = str(meta.get("segment_end_label") or "").strip()
    if start and end:
        return start, end
    return str(record.get("q", "")).strip(), ""


def largest_tasks(records: Sequence[Dict[str, Any]], count: int) -> List[Tuple[str, str]]:
    task_counts = Counter(task_key(record) for record in records)
    return [
        task
        for task, _ in sorted(task_counts.items(), key=lambda item: (-item[1], item[0]))[:count]
    ]


def select_indices(records: Sequence[Dict[str, Any]], args: argparse.Namespace) -> List[int]:
    if args.indices:
        raw_indices = parse_indices(args.indices)
    elif args.top_tasks > 0:
        selected_tasks = set(largest_tasks(records, args.top_tasks))
        raw_indices = [index for index, record in enumerate(records) if task_key(record) in selected_tasks]
    else:
        start = max(0, args.start_index)
        end = len(records) if args.limit <= 0 else min(len(records), start + args.limit)
        raw_indices = list(range(start, end))

    selected = []
    for index in raw_indices:
        if index < 0 or index >= len(records):
            raise IndexError(f"Annotation index out of range: {index}")
        record = records[index]
        if args.video_id and args.video_id not in str(record.get("video_id", "")):
            continue
        if args.task_contains and args.task_contains.lower() not in str(record.get("q", "")).lower():
            continue
        selected.append(index)
    return selected


def save_request_artifacts(
    sample_dir: Path,
    frames: Sequence[Image.Image],
    request_meta: Dict[str, Any],
    save_images: bool,
) -> None:
    ensure_dir(sample_dir)
    if save_images:
        frame_dir = ensure_dir(sample_dir / "sent_obs")
        for index, image in enumerate(frames):
            image.save(frame_dir / f"obs_{index}.png")
    (sample_dir / "request_meta.json").write_text(
        json.dumps(request_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_result_record(
    annotation_index: int,
    record: Dict[str, Any],
    response: Dict[str, Any],
    history_mode: str,
    selected_frame_indices: Sequence[int],
    resolved_frame_paths: Sequence[str],
) -> Dict[str, Any]:
    expected_text = record.get("a", "")
    predicted_text = response.get("predicted_text", "")
    expected_parsed = parse_action_text(expected_text)
    predicted_parsed = response.get("parsed_action") or parse_action_text(predicted_text)
    return {
        "annotation_index": annotation_index,
        "video_id": record.get("video_id"),
        "instruction": record.get("q"),
        "expected_text": expected_text,
        "predicted_text": predicted_text,
        "expected_parsed_action": expected_parsed,
        "predicted_parsed_action": predicted_parsed,
        "history_mode": history_mode,
        "selected_frame_indices": list(selected_frame_indices),
        "num_annotation_frames": len(record.get("frames", [])),
        "resolved_frame_paths": list(resolved_frame_paths),
        "status": response.get("status"),
        "latency_ms": response.get("latency_ms"),
        "client_latency_s": response.get("_client_latency_s"),
        "is_text_exact_match": normalize_text(predicted_text) == normalize_text(expected_text),
        "is_action_match": action_signature(predicted_parsed) == action_signature(expected_parsed),
        "raw_response": response,
    }


def summarize_results(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    status_counts = Counter(str(item.get("status")) for item in results)
    expected_actions = Counter(str(action_signature(item["expected_parsed_action"])) for item in results)
    predicted_actions = Counter(str(action_signature(item["predicted_parsed_action"])) for item in results)
    text_matches = sum(1 for item in results if item.get("is_text_exact_match"))
    action_matches = sum(1 for item in results if item.get("is_action_match"))
    return {
        "total": total,
        "status_counts": dict(status_counts),
        "text_exact_match": text_matches,
        "text_exact_match_rate": text_matches / max(total, 1),
        "action_match": action_matches,
        "action_match_rate": action_matches / max(total, 1),
        "expected_actions": dict(expected_actions),
        "predicted_actions": dict(predicted_actions),
    }


def summarize_trajectories(
    records: Sequence[Dict[str, Any]],
    selected_indices: Sequence[int],
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    selected_by_video: Dict[str, List[int]] = {}
    for annotation_index in selected_indices:
        video_id = str(records[annotation_index].get("video_id", ""))
        selected_by_video.setdefault(video_id, []).append(annotation_index)

    results_by_video: Dict[str, List[Dict[str, Any]]] = {}
    for result in results:
        results_by_video.setdefault(str(result.get("video_id", "")), []).append(result)

    trajectories = []
    for video_id, trajectory_indices in selected_by_video.items():
        attempted = results_by_video.get(video_id, [])
        first_mismatch = next((item for item in attempted if not item.get("is_action_match")), None)
        covered_gt_samples = sum(int(item.get("num_gt_actions_consumed", 1)) for item in attempted if item.get("is_action_match"))
        matched_requests = sum(1 for item in attempted if item.get("is_action_match"))
        full_success = covered_gt_samples == len(trajectory_indices) and first_mismatch is None
        entry = {
            "video_id": video_id,
            "instruction": records[trajectory_indices[0]].get("q"),
            "num_samples": len(trajectory_indices),
            "num_attempted": len(attempted),
            "matched_prefix_samples": covered_gt_samples,
            "matched_prefix_gt_samples": covered_gt_samples,
            "matched_prefix_requests": matched_requests,
            "full_success": full_success,
            "first_mismatch": None,
        }
        if first_mismatch is not None:
            entry["first_mismatch"] = {
                "annotation_index": first_mismatch.get("annotation_index"),
                "step_in_trajectory": trajectory_indices.index(first_mismatch["annotation_index"]),
                "num_annotation_frames": first_mismatch.get("num_annotation_frames"),
                "expected_text": first_mismatch.get("expected_text"),
                "predicted_text": first_mismatch.get("predicted_text"),
                "expected_parsed_action": first_mismatch.get("expected_parsed_action"),
                "predicted_parsed_action": first_mismatch.get("predicted_parsed_action"),
                "candidate_gt_prefix": first_mismatch.get("candidate_gt_prefix"),
            }
        trajectories.append(entry)

    return {
        "num_trajectories": len(trajectories),
        "num_full_success": sum(1 for item in trajectories if item["full_success"]),
        "full_success_rate": sum(1 for item in trajectories if item["full_success"]) / max(len(trajectories), 1),
        "trajectories": trajectories,
    }


async def run(args: argparse.Namespace) -> None:
    annotations_path = Path(args.annotations).expanduser().resolve()
    records = json.loads(annotations_path.read_text(encoding="utf-8"))
    indices = select_indices(records, args)
    if not indices:
        raise ValueError("No annotation records selected")
    if args.allow_equivalent_action_prefix and not args.stop_after_first_mismatch_per_video:
        raise ValueError("--allow-equivalent-action-prefix requires --stop-after-first-mismatch-per-video")

    trajectory_indices_by_video: Dict[str, List[int]] = {}
    trajectory_position_by_index: Dict[int, int] = {}
    for annotation_index in indices:
        video_id = str(records[annotation_index].get("video_id", ""))
        trajectory_position_by_index[annotation_index] = len(trajectory_indices_by_video.setdefault(video_id, []))
        trajectory_indices_by_video[video_id].append(annotation_index)

    run_dir = ensure_dir(Path(args.run_dir).expanduser() / f"navila_replay_dog_{now_ts()}")
    server_url = f"ws://{args.server_host}:{args.server_port}"
    config = {
        "annotations": str(annotations_path),
        "server_url": server_url,
        "num_video_frames": args.num_video_frames,
        "history_mode": args.history_mode,
        "allow_equivalent_action_prefix": args.allow_equivalent_action_prefix,
        "indices": indices,
        "top_tasks": args.top_tasks,
        "selected_tasks": [
            {"start_label": start, "end_label": end}
            for start, end in largest_tasks([records[index] for index in indices], args.top_tasks)
        ] if args.top_tasks > 0 else [],
        "dry_run": args.dry_run,
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Replay run directory: %s", run_dir)
    logger.info("Selected %d annotation records from %s", len(indices), annotations_path)
    if not args.dry_run:
        pong = await ws_ping(server_url, args.server_preflight_timeout)
        logger.info("Inference server preflight ok: %s", pong)

    results: List[Dict[str, Any]] = []
    failed_video_ids = set()
    consumed_annotation_indices = set()
    rollout_images_by_video: Dict[str, List[Image.Image]] = {}
    rollout_paths_by_video: Dict[str, List[str]] = {}
    jsonl_path = run_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        for order, annotation_index in enumerate(indices):
            record = records[annotation_index]
            video_id = str(record.get("video_id", ""))
            if args.stop_after_first_mismatch_per_video and video_id in failed_video_ids:
                continue
            if annotation_index in consumed_annotation_indices:
                continue
            images, resolved_paths = load_record_images(annotations_path, record)
            effective_history_mode = args.history_mode
            if args.allow_equivalent_action_prefix:
                effective_history_mode = "macro-rollout"
                rollout_images = rollout_images_by_video.setdefault(video_id, [])
                rollout_paths = rollout_paths_by_video.setdefault(video_id, [])
                rollout_images.append(images[-1])
                rollout_paths.append(resolved_paths[-1])
                model_frames, selected_frame_indices = uniform_navila_history(
                    rollout_images,
                    args.num_video_frames,
                )
                resolved_paths = list(rollout_paths)
            else:
                model_frames, selected_frame_indices = build_model_frames(
                    images,
                    args.num_video_frames,
                    args.history_mode,
                )
            request_meta = {
                "replay_order": order,
                "annotation_index": annotation_index,
                "video_id": record.get("video_id"),
                "history_mode": effective_history_mode,
                "selected_frame_indices": selected_frame_indices,
                "num_annotation_frames": len(images),
                "num_video_frames": args.num_video_frames,
                "expected_action": record.get("a"),
                "instruction": record.get("q"),
                "source": "offline_dataset_replay_dog",
            }
            sample_dir = run_dir / f"sample_{order:04d}_ann_{annotation_index:06d}"
            save_request_artifacts(sample_dir, model_frames, request_meta, not args.no_save_images)

            if args.dry_run:
                expected_parsed = parse_action_text(record.get("a", ""))
                result = {
                    "annotation_index": annotation_index,
                    "video_id": record.get("video_id"),
                    "instruction": record.get("q"),
                    "expected_text": record.get("a", ""),
                    "expected_parsed_action": expected_parsed,
                    "predicted_text": "",
                    "predicted_parsed_action": {"action": "not_run"},
                    "history_mode": args.history_mode,
                    "selected_frame_indices": selected_frame_indices,
                    "num_annotation_frames": len(images),
                    "resolved_frame_paths": resolved_paths,
                    "status": "dry_run",
                    "is_text_exact_match": False,
                    "is_action_match": False,
                }
                response = {"status": "dry_run"}
            else:
                response = await ws_infer(
                    server_url,
                    model_frames,
                    str(record.get("q", "")),
                    args.timeout_s,
                    request_meta,
                )
                (sample_dir / "response.json").write_text(
                    json.dumps(response, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                result = build_result_record(
                    annotation_index,
                    record,
                    response,
                    effective_history_mode,
                    selected_frame_indices,
                    resolved_paths,
                )

            if args.allow_equivalent_action_prefix and not args.dry_run:
                trajectory_indices = trajectory_indices_by_video[video_id]
                trajectory_position = trajectory_position_by_index[annotation_index]
                is_equivalent, consumed_indices = match_equivalent_gt_prefix(
                    result["predicted_parsed_action"],
                    records,
                    trajectory_indices,
                    trajectory_position,
                )
                result["is_action_match"] = is_equivalent
                result["num_gt_actions_consumed"] = len(consumed_indices) if is_equivalent else 0
                result["consumed_annotation_indices"] = consumed_indices if is_equivalent else []
                result["candidate_gt_prefix"] = [records[index].get("a", "") for index in consumed_indices]
                if is_equivalent:
                    consumed_annotation_indices.update(consumed_indices[1:])
            else:
                result["num_gt_actions_consumed"] = 1 if result.get("is_action_match") else 0

            results.append(result)
            jsonl_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            jsonl_file.flush()
            logger.info(
                "[%d/%d] ann=%d action_match=%s status=%s pred=%s gt=%s",
                order + 1,
                len(indices),
                annotation_index,
                result.get("is_action_match"),
                result.get("status"),
                result.get("predicted_text") or "<dry-run>",
                record.get("a"),
            )
            if response.get("type") == "error" and args.stop_on_error:
                break
            if args.stop_after_first_mismatch_per_video and not result.get("is_action_match"):
                failed_video_ids.add(video_id)

    summary = summarize_results(results)
    trajectory_summary = summarize_trajectories(records, indices, results)
    summary["trajectory_gating"] = {
        "enabled": args.stop_after_first_mismatch_per_video,
        "allow_equivalent_action_prefix": args.allow_equivalent_action_prefix,
        "num_trajectories": trajectory_summary["num_trajectories"],
        "num_full_success": trajectory_summary["num_full_success"],
        "full_success_rate": trajectory_summary["full_success_rate"],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "trajectory_summary.json").write_text(
        json.dumps(trajectory_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Summary: %s", json.dumps(summary, ensure_ascii=False))
    logger.info("Saved replay artifacts to %s", run_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Offline Go2 NaVILA dataset websocket replay client")
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8001)
    parser.add_argument("--server-preflight-timeout", type=float, default=30.0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--num-video-frames", type=int, default=8)
    parser.add_argument(
        "--history-mode",
        choices=["annotation", "current-only", "repeat-current"],
        default="annotation",
        help="annotation uses stored frame history; current-only simulates the first live request; repeat-current is diagnostic.",
    )
    parser.add_argument("--indices", default="", help="Comma list or ranges, e.g. 0,1,8-12")
    parser.add_argument(
        "--top-tasks",
        type=int,
        default=0,
        help="Select every record belonging to the N tasks with the most annotation samples.",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1, help="Number of records if --indices is not set; <=0 means all")
    parser.add_argument("--video-id", default="", help="Keep selected records whose video_id contains this substring")
    parser.add_argument("--task-contains", default="", help="Keep selected records whose instruction contains this substring")
    parser.add_argument("--run-dir", default="./runs_navila_replay_dog")
    parser.add_argument("--dry-run", action="store_true", help="Build and save websocket requests without contacting a server")
    parser.add_argument("--no-save-images", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--stop-after-first-mismatch-per-video",
        action="store_true",
        help="For each video_id, stop replaying later samples after its first action mismatch while continuing other trajectories.",
    )
    parser.add_argument(
        "--allow-equivalent-action-prefix",
        action="store_true",
        help=(
            "During first-mismatch gating, accept one predicted macro action when it exactly equals the sum of "
            "consecutive same-direction GT actions, and advance to the resulting endpoint observation."
        ),
    )
    return parser.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
