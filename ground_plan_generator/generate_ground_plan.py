#!/usr/bin/env python3
"""Generate a validated semantic Ground Plan from UAV evidence and a DEM."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
NAVIGATION_MODES = {"search", "approach", "pass_through", "align", "verify", "handoff"}

SYSTEM_PROMPT = """You are the planning module for a ground navigation robot in a heterogeneous robot system.
An UAV has explored using only front-view cameras and written a Drone-EgoView Memory (DEM). Convert that evidence
into a short, executable, visually grounded semantic Ground Plan for the ground robot.

Safety and evidence rules:
1. The UAV view is not a metric map and may differ strongly from the ground robot view.
2. Never invent metric distances, global coordinates, traversability, rooms, objects, or directions absent from evidence.
3. Every visual anchor must cite one or more DEM keyframe IDs. If evidence is insufficient, expose uncertainty and add
   a scan/verify subgoal instead of guessing.
4. Describe what the ground robot should seek and verify. Do not output low-level motor commands or a complete path.
5. Prefer stable landmarks such as doors, corridor boundaries, furniture, and distinctive target appearance.
6. Treat captions and detector outputs as uncertain observations, not facts. Respect confidence and contradictions.
7. Return exactly one JSON object and no Markdown or commentary.
"""

OUTPUT_SPEC = """The JSON object must have exactly this semantic structure:
{
  "schema_version": "1.0",
  "task": "original task",
  "plan_summary": "one concise sentence",
  "source_keyframe_ids": ["IDs actually used"],
  "ground_plan": [
    {
      "subgoal_id": 0,
      "navigation_mode": "search|approach|pass_through|align|verify|handoff",
      "instruction": "semantic instruction for the ground robot",
      "visual_anchor": {
        "description": "visible landmark or target appearance",
        "source_keyframe_ids": ["DEM keyframe IDs supporting this anchor"]
      },
      "expected_observation": "what should become visible from the ground view",
      "success_condition": "visually or locally verifiable completion condition",
      "failure_signals": ["observable mismatch or timeout condition"],
      "recovery_action": "scan, backtrack to a prior anchor, or request UAV re-observation",
      "confidence": 0.0
    }
  ],
  "handoff_condition": {
    "all_of": ["conditions that must all be verified before manipulation"],
    "verification_instruction": "how to verify them from the ground robot",
    "on_failure": "what to do when handoff is unsafe"
  },
  "recovery_policy": [
    {"trigger": "observable failure", "action": "safe semantic recovery", "return_to_subgoal_id": 0}
  ],
  "uncertainties": [
    {"field": "uncertain item", "description": "why uncertain", "confidence": 0.0, "mitigation": "verification step"}
  ]
}

Use sequential subgoal IDs starting at 0. confidence must be in [0, 1]. Empty uncertainties is allowed. Ground Plan
must end with a verify or handoff subgoal. Keep the plan compact, normally 2-6 subgoals.
"""


class PlanValidationError(ValueError):
    """Raised when generated output does not satisfy the Ground Plan contract."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def read_json(path: Path) -> Dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_nonempty_string(value: Any, field: str, errors: List[str]) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{field} must be a non-empty string")


def require_string_list(value: Any, field: str, errors: List[str], allow_empty: bool = False) -> None:
    if not isinstance(value, list) or (not allow_empty and not value):
        errors.append(f"{field} must be {'a' if allow_empty else 'a non-empty'} list")
        return
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"{field}[{index}] must be a non-empty string")


def dem_keyframe_ids(dem: Mapping[str, Any]) -> List[str]:
    ids: List[str] = []
    for index, frame in enumerate(dem.get("keyframes", [])):
        if not isinstance(frame, dict):
            raise ValueError(f"DEM keyframes[{index}] must be an object")
        frame_id = frame.get("id")
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise ValueError(f"DEM keyframes[{index}].id must be a non-empty string")
        if frame_id in ids:
            raise ValueError(f"Duplicate DEM keyframe id: {frame_id}")
        ids.append(frame_id)
    if not ids:
        raise ValueError("DEM must contain at least one keyframe")
    return ids


def validate_ground_plan(plan: Mapping[str, Any], valid_keyframe_ids: Iterable[str]) -> None:
    errors: List[str] = []
    valid_ids = set(valid_keyframe_ids)

    if plan.get("schema_version") != "1.0":
        errors.append("schema_version must equal '1.0'")
    require_nonempty_string(plan.get("task"), "task", errors)
    require_nonempty_string(plan.get("plan_summary"), "plan_summary", errors)
    require_string_list(plan.get("source_keyframe_ids"), "source_keyframe_ids", errors)

    source_ids = plan.get("source_keyframe_ids", [])
    if isinstance(source_ids, list):
        unknown = sorted({value for value in source_ids if isinstance(value, str)} - valid_ids)
        if unknown:
            errors.append(f"source_keyframe_ids contains unknown IDs: {unknown}")

    subgoals = plan.get("ground_plan")
    if not isinstance(subgoals, list) or not subgoals:
        errors.append("ground_plan must be a non-empty list")
        subgoals = []
    for index, subgoal in enumerate(subgoals):
        prefix = f"ground_plan[{index}]"
        if not isinstance(subgoal, dict):
            errors.append(f"{prefix} must be an object")
            continue
        if subgoal.get("subgoal_id") != index:
            errors.append(f"{prefix}.subgoal_id must equal {index}")
        if subgoal.get("navigation_mode") not in NAVIGATION_MODES:
            errors.append(f"{prefix}.navigation_mode must be one of {sorted(NAVIGATION_MODES)}")
        require_nonempty_string(subgoal.get("instruction"), f"{prefix}.instruction", errors)
        require_nonempty_string(subgoal.get("expected_observation"), f"{prefix}.expected_observation", errors)
        require_nonempty_string(subgoal.get("success_condition"), f"{prefix}.success_condition", errors)
        require_string_list(subgoal.get("failure_signals"), f"{prefix}.failure_signals", errors)
        require_nonempty_string(subgoal.get("recovery_action"), f"{prefix}.recovery_action", errors)

        confidence = subgoal.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not math.isfinite(confidence):
            errors.append(f"{prefix}.confidence must be a finite number")
        elif not 0.0 <= float(confidence) <= 1.0:
            errors.append(f"{prefix}.confidence must be in [0, 1]")

        anchor = subgoal.get("visual_anchor")
        if not isinstance(anchor, dict):
            errors.append(f"{prefix}.visual_anchor must be an object")
        else:
            require_nonempty_string(anchor.get("description"), f"{prefix}.visual_anchor.description", errors)
            anchor_ids = anchor.get("source_keyframe_ids")
            require_string_list(anchor_ids, f"{prefix}.visual_anchor.source_keyframe_ids", errors)
            if isinstance(anchor_ids, list):
                unknown = sorted({value for value in anchor_ids if isinstance(value, str)} - valid_ids)
                if unknown:
                    errors.append(f"{prefix}.visual_anchor contains unknown IDs: {unknown}")

    if subgoals and isinstance(subgoals[-1], dict):
        if subgoals[-1].get("navigation_mode") not in {"verify", "handoff"}:
            errors.append("the final subgoal navigation_mode must be verify or handoff")

    handoff = plan.get("handoff_condition")
    if not isinstance(handoff, dict):
        errors.append("handoff_condition must be an object")
    else:
        require_string_list(handoff.get("all_of"), "handoff_condition.all_of", errors)
        require_nonempty_string(
            handoff.get("verification_instruction"), "handoff_condition.verification_instruction", errors
        )
        require_nonempty_string(handoff.get("on_failure"), "handoff_condition.on_failure", errors)

    recovery = plan.get("recovery_policy")
    if not isinstance(recovery, list) or not recovery:
        errors.append("recovery_policy must be a non-empty list")
    else:
        for index, item in enumerate(recovery):
            prefix = f"recovery_policy[{index}]"
            if not isinstance(item, dict):
                errors.append(f"{prefix} must be an object")
                continue
            require_nonempty_string(item.get("trigger"), f"{prefix}.trigger", errors)
            require_nonempty_string(item.get("action"), f"{prefix}.action", errors)
            target = item.get("return_to_subgoal_id")
            if not isinstance(target, int) or isinstance(target, bool) or target < 0 or target >= len(subgoals):
                errors.append(f"{prefix}.return_to_subgoal_id must reference an existing subgoal")

    uncertainties = plan.get("uncertainties")
    if not isinstance(uncertainties, list):
        errors.append("uncertainties must be a list")
    else:
        for index, item in enumerate(uncertainties):
            prefix = f"uncertainties[{index}]"
            if not isinstance(item, dict):
                errors.append(f"{prefix} must be an object")
                continue
            for field in ("field", "description", "mitigation"):
                require_nonempty_string(item.get(field), f"{prefix}.{field}", errors)
            confidence = item.get("confidence")
            if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
                errors.append(f"{prefix}.confidence must be a number")
            elif not 0.0 <= float(confidence) <= 1.0:
                errors.append(f"{prefix}.confidence must be in [0, 1]")

    if errors:
        raise PlanValidationError(errors)


def extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Model response does not contain a valid JSON object")


def parse_image_overrides(values: Sequence[str]) -> Dict[str, Path]:
    overrides: Dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--uav-image must use KEYFRAME_ID=PATH, got: {value}")
        frame_id, raw_path = value.split("=", 1)
        frame_id = frame_id.strip()
        path = Path(raw_path).expanduser().resolve()
        if not frame_id:
            raise ValueError(f"Missing keyframe ID in --uav-image {value}")
        if frame_id in overrides:
            raise ValueError(f"Duplicate --uav-image for keyframe {frame_id}")
        overrides[frame_id] = path
    return overrides


def resolve_uav_images(
    dem: Mapping[str, Any], dem_path: Path, overrides: Mapping[str, Path], max_images: int
) -> List[Tuple[str, Path]]:
    known_ids = set(dem_keyframe_ids(dem))
    unknown_overrides = sorted(set(overrides) - known_ids)
    if unknown_overrides:
        raise ValueError(f"--uav-image contains IDs absent from DEM: {unknown_overrides}")

    images: List[Tuple[str, Path]] = []
    for frame in dem["keyframes"]:
        frame_id = frame["id"]
        path: Optional[Path] = overrides.get(frame_id)
        if path is None and frame.get("image_path"):
            path = Path(str(frame["image_path"])).expanduser()
            if not path.is_absolute():
                path = (dem_path.parent / path).resolve()
        if path is None:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Image for keyframe {frame_id} does not exist: {path}")
        images.append((frame_id, path))

    missing_overrides = sorted(set(overrides) - {frame_id for frame_id, _ in images})
    if missing_overrides:
        raise FileNotFoundError(f"Could not resolve image overrides: {missing_overrides}")
    if not images:
        raise ValueError("No UAV images resolved. Add keyframes[].image_path or pass --uav-image ID=PATH")
    if len(images) > max_images:
        print(
            f"[Warning] DEM resolves {len(images)} images; using the first {max_images}. "
            "Curate DEM keyframes or increase --max-images.",
            file=sys.stderr,
        )
        images = images[:max_images]
    return images


def image_content(path: Path, min_pixels: int, max_pixels: int) -> Dict[str, Any]:
    return {
        "type": "image",
        "image": f"file://{path}",
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
    }


def build_messages(
    task: str,
    dem: Mapping[str, Any],
    uav_images: Sequence[Tuple[str, Path]],
    ground_image: Optional[Path],
    min_pixels: int,
    max_pixels: int,
    previous_response: Optional[str] = None,
    validation_errors: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "The following images are selected UAV front-view keyframes. Each image is preceded by its DEM ID. "
                "Use only cited evidence."
            ),
        }
    ]
    for frame_id, path in uav_images:
        content.append({"type": "text", "text": f"UAV keyframe ID: {frame_id}; filename: {path.name}"})
        content.append(image_content(path, min_pixels=min_pixels, max_pixels=max_pixels))

    if ground_image is not None:
        content.append(
            {
                "type": "text",
                "text": (
                    "Ground robot current front-view image. Use it only to initialize the first subgoal and to assess "
                    "cross-view ambiguity; do not assume it shares the UAV pose."
                ),
            }
        )
        content.append(image_content(ground_image, min_pixels=min_pixels, max_pixels=max_pixels))
    else:
        content.append(
            {
                "type": "text",
                "text": (
                    "No ground robot current image is available. "
                    "The first subgoal must begin with visual search/verification."
                ),
            }
        )

    user_prompt = (
        f"Task:\n{task}\n\n"
        f"Drone-EgoView Memory (DEM):\n{json.dumps(dem, ensure_ascii=False, indent=2)}\n\n"
        f"{OUTPUT_SPEC}"
    )
    if previous_response is not None:
        error_lines = "\n".join(f"- {error}" for error in (validation_errors or []))
        user_prompt += (
            "\n\nYour previous response failed validation. Correct it while preserving evidence-grounded content.\n"
            f"Validation errors:\n{error_lines}\n\nPrevious response:\n{previous_response}"
        )
    content.append({"type": "text", "text": user_prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def load_qwen(model_path: str, device: str) -> Tuple[Any, Any, Any]:
    try:
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Missing Qwen3-VL dependencies. Install torch, transformers, qwen-vl-utils, and Pillow."
        ) from exc

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    print(f"[Load] model={model_path} device={device} dtype={dtype}")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(torch.device(device))
    return model, processor, process_vision_info


def run_inference(
    messages: Sequence[Mapping[str, Any]],
    model: Any,
    processor: Any,
    process_vision_info: Any,
    max_new_tokens: int,
    temperature: float,
) -> str:
    import torch

    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {key: (value.to(model.device) if hasattr(value, "to") else value) for key, value in inputs.items()}
    do_sample = temperature > 0
    generation_args: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        generation_args["temperature"] = temperature
        generation_args["top_p"] = 0.9

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_args)
    trimmed = [output[len(input_ids) :] for input_ids, output in zip(inputs["input_ids"], generated_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def generate_validated_plan(
    args: argparse.Namespace,
    dem: Mapping[str, Any],
    uav_images: Sequence[Tuple[str, Path]],
    ground_image: Optional[Path],
) -> Tuple[Dict[str, Any], str, int, float]:
    model, processor, process_vision_info = load_qwen(args.model, args.device)
    valid_ids = dem_keyframe_ids(dem)
    previous_response: Optional[str] = None
    errors: Optional[List[str]] = None
    started = time.perf_counter()

    for attempt in range(args.repair_attempts + 1):
        messages = build_messages(
            task=args.task,
            dem=dem,
            uav_images=uav_images,
            ground_image=ground_image,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            previous_response=previous_response,
            validation_errors=errors,
        )
        response = run_inference(
            messages=messages,
            model=model,
            processor=processor,
            process_vision_info=process_vision_info,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        try:
            plan = extract_json_object(response)
            validate_ground_plan(plan, valid_ids)
            return plan, response, attempt + 1, time.perf_counter() - started
        except (ValueError, PlanValidationError) as exc:
            errors = exc.errors if isinstance(exc, PlanValidationError) else [str(exc)]
            previous_response = response
            print(f"[Validate] attempt {attempt + 1} failed: {'; '.join(errors)}", file=sys.stderr)

    raise PlanValidationError(errors or ["Generation failed without a validation error"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a validated semantic Ground Plan from UAV images and Drone-EgoView Memory."
    )
    parser.add_argument("--task", required=True, help="Natural-language end-to-end task.")
    parser.add_argument("--dem", type=Path, required=True, help="Path to DEM JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Output Ground Plan JSON path.")
    parser.add_argument(
        "--uav-image",
        action="append",
        default=[],
        metavar="KEYFRAME_ID=PATH",
        help="Override/add a DEM keyframe image path. May be repeated.",
    )
    parser.add_argument("--ground-image", type=Path, help="Optional current ground robot front-view image.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local model path or Hugging Face model ID.")
    parser.add_argument("--device", default="cuda:0", help="Inference device after CUDA_VISIBLE_DEVICES remapping.")
    parser.add_argument("--max-images", type=int, default=16, help="Maximum number of UAV keyframes sent to the VLM.")
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=768 * 28 * 28)
    parser.add_argument("--max-new-tokens", type=int, default=1800)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 uses deterministic greedy decoding.")
    parser.add_argument("--repair-attempts", type=int, default=1, help="Retries after JSON/schema validation failure.")
    parser.add_argument("--raw-output", type=Path, help="Optional path for the model's final raw response.")
    parser.add_argument(
        "--validate-plan",
        type=Path,
        help="Validate an existing Ground Plan against the DEM without loading the model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dem_path = args.dem.expanduser().resolve()
    dem = read_json(dem_path)
    valid_ids = dem_keyframe_ids(dem)

    if args.validate_plan is not None:
        plan = read_json(args.validate_plan.expanduser().resolve())
        validate_ground_plan(plan, valid_ids)
        print(f"[OK] Valid Ground Plan: {args.validate_plan}")
        return

    if args.max_images < 1:
        raise ValueError("--max-images must be >= 1")
    if args.min_pixels < 1 or args.max_pixels < args.min_pixels:
        raise ValueError("Require 1 <= --min-pixels <= --max-pixels")
    if args.repair_attempts < 0:
        raise ValueError("--repair-attempts must be >= 0")

    overrides = parse_image_overrides(args.uav_image)
    uav_images = resolve_uav_images(dem, dem_path, overrides, args.max_images)
    ground_image = args.ground_image.expanduser().resolve() if args.ground_image else None
    if ground_image is not None and not ground_image.is_file():
        raise FileNotFoundError(f"Ground image does not exist: {ground_image}")

    print(f"[Input] task={args.task}")
    print(f"[Input] DEM={dem_path} keyframes={len(valid_ids)} images={len(uav_images)}")
    print(f"[Input] ground_image={ground_image or 'none'}")
    plan, raw_response, attempts, elapsed = generate_validated_plan(args, dem, uav_images, ground_image)
    write_json(args.output.expanduser().resolve(), plan)
    if args.raw_output:
        raw_path = args.raw_output.expanduser().resolve()
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(raw_response + "\n", encoding="utf-8")
    print(
        f"[OK] Ground Plan subgoals={len(plan['ground_plan'])} attempts={attempts} "
        f"elapsed={elapsed:.1f}s output={args.output.expanduser().resolve()}"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
