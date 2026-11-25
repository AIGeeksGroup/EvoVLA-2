"""
One-shot smoke test for the NaVILA real-robot inference stack.

This loads the same service code used by the WebSocket server, runs one
generate() call on repeated local images, and exits. It is useful because a
low-level CUDA floating point exception kills the Python process before the
WebSocket service can return an error.
"""

import argparse
import json
import os
from pathlib import Path

from PIL import Image

from evaluation.real_navila.navila_infer_service import (
    NaVILAInferenceService,
    parse_torch_dtype,
)


DEFAULT_MODEL_PATH = "train_out/checkpoints/navila-8b-realnav-dog-marked-plus0629-sft/checkpoint-210"
DEFAULT_IMAGE = (
    "dataset/data_dog/marked_capture/"
    "20260703_152750/images/00000001_1783063671214462188.jpg"
)
DEFAULT_INSTRUCTION = "Navigate from the wall-side starting point to the curtain and stop in front of it."
DEFAULT_ANNOTATIONS = (
    "dataset/data_dog/"
    "NaVILA-RealNav-Dog-Marked-Plus0629/annotations.json"
)


def parse_args():
    parser = argparse.ArgumentParser("NaVILA one-shot inference smoke test")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--annotations", default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--annotation-index", type=int, default=None)
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--torch-dtype", default="float16", choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32"])
    parser.add_argument("--num-video-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--conv-mode", default="llama_3")
    parser.add_argument("--disable-cache", action="store_true")
    parser.add_argument("--attn-implementation", default=None, choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--score-action-candidates", action="store_true")
    return parser.parse_args()


def resolve_annotation_frame(annotations_path: Path, rel_path: str) -> Path:
    candidates = [
        Path(__file__).resolve().parents[2] / rel_path,
        annotations_path.parent / "train" / rel_path,
        annotations_path.parent.parent / rel_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
        if candidate.is_symlink():
            target = Path(os.readlink(candidate))
            if target.exists():
                return target
            fixed_target = Path(str(target).replace("/navila/data_dog/", "/navila/dataset/data_dog/"))
            if fixed_target.exists():
                return fixed_target
    raise FileNotFoundError(candidates[1])


def main():
    args = parse_args()
    if args.annotation_index is not None:
        annotations_path = Path(args.annotations)
        if not annotations_path.exists():
            raise FileNotFoundError(annotations_path)
        records = json.loads(annotations_path.read_text(encoding="utf-8"))
        record = records[args.annotation_index]
        instruction = record["q"]
        frames = []
        for rel_path in record["frames"]:
            frame_path = resolve_annotation_frame(annotations_path, rel_path)
            frames.append(Image.open(frame_path).convert("RGB"))
    else:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        image = Image.open(image_path).convert("RGB")
        frames = [image.copy() for _ in range(args.num_video_frames)]
        instruction = args.instruction

    service = NaVILAInferenceService(
        model_path=args.model_path,
        host="127.0.0.1",
        port=0,
        device=args.device,
        num_video_frames=args.num_video_frames,
        conv_mode=args.conv_mode,
        max_new_tokens=args.max_new_tokens,
        torch_dtype=parse_torch_dtype(args.torch_dtype),
        disable_cache=args.disable_cache,
        attn_implementation=args.attn_implementation,
        score_action_candidates=args.score_action_candidates,
    )
    pred_text, fallback_used, candidate_scores = service.predict_action_text(frames, instruction)
    parsed = service.parse_action_text(pred_text)
    print(
        json.dumps(
            {
                "status": "success",
                "instruction": instruction,
                "num_frames": len(frames),
                "predicted_text": pred_text,
                "parsed_action": parsed,
                "fallback_used": fallback_used,
                "candidate_scores": candidate_scores[:3],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
