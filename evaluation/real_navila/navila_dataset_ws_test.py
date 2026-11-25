import argparse
import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Dict, List

import websockets
from PIL import Image


def encode_image_to_b64(image_path: Path) -> str:
    with Image.open(image_path).convert("RGB") as img:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_request(sample: Dict, image_root: Path) -> Dict:
    req = {
        "type": "inference_request",
        "instruction": sample["q"],
        "meta": {
            "sample_video_id": sample.get("video_id"),
            "ground_truth": sample.get("a"),
        },
    }
    for i, rel_path in enumerate(sample["frames"]):
        req[f"obs_{i}"] = encode_image_to_b64(image_root / rel_path)
    return req


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


async def infer_once(server_url: str, req: Dict, timeout_s: float) -> Dict:
    async with websockets.connect(server_url, ping_interval=None, max_size=None) as ws:
        await ws.send(json.dumps(req, ensure_ascii=False))
        resp_raw = await asyncio.wait_for(ws.recv(), timeout=timeout_s)
    return json.loads(resp_raw)


async def main():
    parser = argparse.ArgumentParser("NaVILA dataset websocket test")
    parser.add_argument(
        "--ann-path",
        type=str,
        default="dataset/NaVILA-RealNav/annotations.json",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default="dataset/NaVILA-RealNav/train",
    )
    parser.add_argument("--server-host", type=str, default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8001)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--save-json", type=str, default="")
    args = parser.parse_args()

    ann_path = Path(args.ann_path)
    image_root = Path(args.image_root)
    samples = json.loads(ann_path.read_text(encoding="utf-8"))

    start = max(0, args.start_index)
    end = min(len(samples), start + args.num_samples)
    server_url = f"ws://{args.server_host}:{args.server_port}"

    results: List[Dict] = []
    exact_match = 0

    print(f"Testing server {server_url} with samples [{start}, {end}) from {ann_path}")
    for idx in range(start, end):
        sample = samples[idx]
        req = build_request(sample, image_root)
        resp = await infer_once(server_url, req, args.timeout_s)

        pred_text = resp.get("predicted_text", "")
        gt_text = sample.get("a", "")
        matched = normalize_text(pred_text) == normalize_text(gt_text)
        exact_match += int(matched)

        item = {
            "sample_index": idx,
            "video_id": sample.get("video_id"),
            "instruction": sample.get("q"),
            "ground_truth": gt_text,
            "predicted_text": pred_text,
            "parsed_action": resp.get("parsed_action"),
            "is_exact_match": matched,
            "latency_ms": resp.get("latency_ms"),
            "status": resp.get("status"),
        }
        results.append(item)

        print(f"[{idx}] match={matched} latency_ms={item['latency_ms']} pred={pred_text}")
        print(f"      gt={gt_text}")

    print(
        f"Exact match: {exact_match}/{len(results)} = "
        f"{(100.0 * exact_match / max(1, len(results))):.2f}%"
    )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
