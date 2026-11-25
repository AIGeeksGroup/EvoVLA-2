"""Offline websocket replay client for the Go2 NaVILA real-robot stack.

This script does not import the Unitree SDK. It replays dataset observations
through the same websocket request shape used by navila_real_infer_client_zh_dog:
obs_0..obs_7 PNG images, an instruction string, and request metadata.
"""

import argparse
import asyncio
import base64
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

REPO_ROOT = Path(__file__).resolve().parents[2]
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
    try:
        return websockets.connect(server_url, proxy=None, **kwargs)
    except TypeError:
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


def select_indices(records: Sequence[Dict[str, Any]], args: argparse.Namespace) -> List[int]:
    if args.indices:
        raw_indices = parse_indices(args.indices)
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
        "fallback_used": response.get("fallback_used"),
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
    fallback_used = sum(1 for item in results if item.get("fallback_used"))
    return {
        "total": total,
        "status_counts": dict(status_counts),
        "text_exact_match": text_matches,
        "text_exact_match_rate": text_matches / max(total, 1),
        "action_match": action_matches,
        "action_match_rate": action_matches / max(total, 1),
        "fallback_used": fallback_used,
        "fallback_used_rate": fallback_used / max(total, 1),
        "expected_actions": dict(expected_actions),
        "predicted_actions": dict(predicted_actions),
    }


async def run(args: argparse.Namespace) -> None:
    annotations_path = Path(args.annotations).expanduser().resolve()
    records = json.loads(annotations_path.read_text(encoding="utf-8"))
    indices = select_indices(records, args)
    if not indices:
        raise ValueError("No annotation records selected")

    run_dir = ensure_dir(Path(args.run_dir).expanduser() / f"navila_replay_dog_{now_ts()}")
    server_url = f"ws://{args.server_host}:{args.server_port}"
    config = {
        "annotations": str(annotations_path),
        "server_url": server_url,
        "num_video_frames": args.num_video_frames,
        "history_mode": args.history_mode,
        "indices": indices,
        "dry_run": args.dry_run,
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Replay run directory: %s", run_dir)
    logger.info("Selected %d annotation records from %s", len(indices), annotations_path)
    if not args.dry_run:
        pong = await ws_ping(server_url, args.server_preflight_timeout)
        logger.info("Inference server preflight ok: %s", pong)

    results: List[Dict[str, Any]] = []
    jsonl_path = run_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        for order, annotation_index in enumerate(indices):
            record = records[annotation_index]
            images, resolved_paths = load_record_images(annotations_path, record)
            model_frames, selected_frame_indices = build_model_frames(
                images,
                args.num_video_frames,
                args.history_mode,
            )
            request_meta = {
                "replay_order": order,
                "annotation_index": annotation_index,
                "video_id": record.get("video_id"),
                "history_mode": args.history_mode,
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
                    args.history_mode,
                    selected_frame_indices,
                    resolved_paths,
                )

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

    summary = summarize_results(results)
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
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
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1, help="Number of records if --indices is not set; <=0 means all")
    parser.add_argument("--video-id", default="", help="Keep selected records whose video_id contains this substring")
    parser.add_argument("--task-contains", default="", help="Keep selected records whose instruction contains this substring")
    parser.add_argument("--run-dir", default="./runs_navila_replay_dog")
    parser.add_argument("--dry-run", action="store_true", help="Build and save websocket requests without contacting a server")
    parser.add_argument("--no-save-images", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
