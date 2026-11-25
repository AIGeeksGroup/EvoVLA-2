"""
NaVILA real-robot inference service (WebSocket).

Protocol:
- request:
  {
    "type": "inference_request",
    "obs_0": "<base64 PNG>",
    ...,
    "obs_7": "<base64 PNG>",
    "instruction": "... optional ...",
    "meta": { ... optional ... }
  }

- response:
  {
    "type": "inference_response",
    "status": "success",
    "inference_id": 0,
    "predicted_text": "The next action is move forward 25 cm.",
    "parsed_action": {"action": "move_forward", "meters": 0.25},
    "delta_actions": [{"dx": 0.25, "dy": 0.0, "dtheta": 0.0}],
    "num_waypoints": 1,
    "is_stop": false,
    "latency_ms": 153
  }
"""

import argparse
import asyncio
import base64
import faulthandler
import io
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
import websockets
from PIL import Image

from evaluation.real_navila.realnav_actions import ALLOWED_ACTION_TEXTS, candidate_scores_to_state
from evaluation.real_navila.realnav_q import build_shadow_decision, evaluate_q_ensemble, load_q_ensemble
from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model


faulthandler.enable(all_threads=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("navila_infer_service")


DEFAULT_INSTRUCTION = "Imagine you are a robot programmed for navigation tasks. Analyze the observation history and output the next action."


def parse_torch_dtype(dtype: str) -> torch.dtype:
    normalized = dtype.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {dtype}")


def apply_llama_eager_attention_patch() -> None:
    """Restore plain LlamaAttention in envs where LlamaDecoderLayer is patched to FlashAttention2."""
    import transformers.models.llama.modeling_llama as llama_mod

    if getattr(llama_mod.LlamaDecoderLayer, "_navila_eager_attention_patch", False):
        return

    original_rotary_forward = llama_mod.LlamaRotaryEmbedding.forward

    def apply_rotary_pos_emb_compat(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        if position_ids is not None:
            batch_indices = torch.arange(position_ids.shape[0], device=position_ids.device).unsqueeze(1)
            cos = cos[batch_indices, position_ids]
            sin = sin[batch_indices, position_ids]
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q * cos) + (llama_mod.rotate_half(q) * sin)
        k_embed = (k * cos) + (llama_mod.rotate_half(k) * sin)
        return q_embed, k_embed

    def rotary_forward_compat(self, x, position_ids=None, seq_len=None):
        if position_ids is None:
            if seq_len is None:
                raise TypeError("LlamaRotaryEmbedding.forward() requires position_ids or seq_len")
            batch_size = x.shape[0]
            position_ids = torch.arange(seq_len, device=x.device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        return original_rotary_forward(self, x, position_ids)

    def eager_decoder_layer_init(self, config):
        llama_mod.nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = llama_mod.LlamaAttention(config=config)
        self.mlp = llama_mod.LlamaMLP(config)
        self.input_layernorm = llama_mod.LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = llama_mod.LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    llama_mod.LlamaRotaryEmbedding.forward = rotary_forward_compat
    llama_mod.LlamaLinearScalingRotaryEmbedding.forward = rotary_forward_compat
    llama_mod.LlamaDynamicNTKScalingRotaryEmbedding.forward = rotary_forward_compat
    llama_mod.apply_rotary_pos_emb = apply_rotary_pos_emb_compat
    llama_mod.LlamaDecoderLayer.__init__ = eager_decoder_layer_init
    llama_mod.LlamaDecoderLayer._navila_eager_attention_patch = True
    logger.info("Applied NaVILA runtime patch: eager LlamaAttention + rotary compatibility")


class NaVILAInferenceService:
    def __init__(
        self,
        model_path: str,
        host: str,
        port: int,
        device: str = "cuda:0",
        num_video_frames: int = 8,
        conv_mode: str = "llama_3",
        max_new_tokens: int = 64,
        torch_dtype: torch.dtype = torch.float16,
        disable_cache: bool = False,
        attn_implementation: str | None = None,
        score_action_candidates: bool = False,
        candidate_temperature: float = 1.0,
        critic_checkpoint: Optional[str] = None,
        policy_mode: str = "generation",
        value_beta: float = 0.5,
        uncertainty_penalty: float = 1.0,
        min_policy_probability: float = 0.02,
    ):
        self.model_path = model_path
        self.host = host
        self.port = port
        self.device = torch.device(device)
        self.num_video_frames = num_video_frames
        self.conv_mode = conv_mode
        self.max_new_tokens = max_new_tokens
        self.torch_dtype = torch_dtype
        self.disable_cache = disable_cache
        self.attn_implementation = attn_implementation
        self.score_action_candidates_enabled = score_action_candidates
        self.candidate_temperature = candidate_temperature
        self.policy_mode = policy_mode
        self.value_beta = value_beta
        self.uncertainty_penalty = uncertainty_penalty
        self.min_policy_probability = min_policy_probability
        self.q_ensemble = None
        self.critic_metadata = None
        self.inference_count = 0

        if candidate_temperature <= 0.0:
            raise ValueError("candidate_temperature must be positive")
        if policy_mode not in {"generation", "shadow"}:
            raise ValueError("Only generation and shadow modes are supported; active RL control is intentionally disabled")
        if policy_mode == "shadow" and not score_action_candidates:
            raise ValueError("policy_mode=shadow requires --score-action-candidates")
        if critic_checkpoint and policy_mode != "shadow":
            raise ValueError("A critic checkpoint may only be loaded in policy_mode=shadow")

        logger.info("Loading NaVILA model from: %s", model_path)
        logger.info("Inference device: %s", self.device)
        logger.info("Inference dtype: %s", self.torch_dtype)
        logger.info("Generation use_cache: %s", not self.disable_cache)
        logger.info("Attention implementation: %s", self.attn_implementation or "checkpoint/default")
        if self.attn_implementation == "eager":
            apply_llama_eager_attention_patch()
        model_name = get_model_name_from_path(model_path)
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            model_path,
            model_name,
            device=device,
            device_map={"": device},
            torch_dtype=self.torch_dtype,
            attn_implementation=self.attn_implementation,
        )
        self.model = self.model.eval()
        if hasattr(self.model, "llm") and hasattr(self.model.llm, "generation_config"):
            self.model.llm.generation_config.temperature = 1.0
            self.model.llm.generation_config.top_p = 1.0
        if critic_checkpoint:
            self.q_ensemble, self.critic_metadata = load_q_ensemble(critic_checkpoint, self.device)
            logger.info(
                "Loaded shadow critic: %s (%d members, %d transitions)",
                critic_checkpoint,
                len(self.q_ensemble),
                int(self.critic_metadata.get("num_transitions", 0)),
            )
        logger.info("Model loaded")

    @staticmethod
    def decode_image(base64_str: str) -> Image.Image:
        img_data = base64.b64decode(base64_str)
        return Image.open(io.BytesIO(img_data)).convert("RGB")

    def collect_obs_images(self, data: Dict) -> List[Image.Image]:
        # Preferred format: obs_0..obs_7
        obs_images = []
        for i in range(self.num_video_frames):
            key = f"obs_{i}"
            if key in data:
                obs_images.append(self.decode_image(data[key]))

        # Compatible format: data["obs_images"] = [base64, ...]
        if not obs_images and "obs_images" in data:
            for b64 in data["obs_images"]:
                obs_images.append(self.decode_image(b64))

        if not obs_images:
            raise ValueError("No observation images found in request")

        # Match NaVILA/VLNCE training and evaluation: left-pad missing history
        # with black observations and keep the latest frames when truncating.
        if len(obs_images) < self.num_video_frames:
            pad_img = Image.new("RGB", obs_images[0].size, (0, 0, 0))
            while len(obs_images) < self.num_video_frames:
                obs_images.insert(0, pad_img.copy())
        elif len(obs_images) > self.num_video_frames:
            obs_images = obs_images[-self.num_video_frames :]

        return obs_images

    def build_prompt(self, instruction: str, n_images: int) -> str:
        question = self.build_question(instruction, n_images)
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    @staticmethod
    def build_question(instruction: str, n_images: int) -> str:
        image_tokens = "<image>\n" * max(0, n_images - 1)
        return (
            "Imagine you are a robot programmed for navigation tasks. You have been given a video "
            f'of historical observations {image_tokens}, and current observation <image>\n. Your assigned task is: "{instruction}" '
            "Analyze this series of images to decide your next action, which could be turning left or right by a specific "
            "degree, moving forward a certain distance, or stop if the task is completed."
        )

    def build_prompt_with_answer(self, instruction: str, n_images: int, answer: str) -> str:
        question = self.build_question(instruction, n_images)
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], answer)
        return conv.get_prompt()

    def generate_text(self, obs_images: List[Image.Image], instruction: str) -> str:
        prompt = self.build_prompt(instruction, len(obs_images))
        input_ids = (
            tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
            .unsqueeze(0)
            .to(self.device)
        )
        image_tensor = process_images(obs_images, self.image_processor, self.model.config).to(
            self.device, dtype=self.torch_dtype
        )

        conv = conv_templates[self.conv_mode].copy()
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping_criteria = KeywordsStoppingCriteria([stop_str], self.tokenizer, input_ids)

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=image_tensor,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                use_cache=not self.disable_cache,
                stopping_criteria=[stopping_criteria],
                pad_token_id=self.tokenizer.eos_token_id,
            )

        outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        if outputs.endswith(stop_str):
            outputs = outputs[: -len(stop_str)]
        return outputs.strip()

    def rank_action_candidates(self, obs_images: List[Image.Image], instruction: str) -> List[Dict]:
        """Score all ten actions without using them to actuate the robot.

        Mean answer-token NLL is exposed as an energy score.  It is useful for
        a compact shadow critic state, but it must not be described as a
        calibrated action probability until replay calibration is complete.
        """

        image_tensor = process_images(obs_images, self.image_processor, self.model.config).to(
            self.device, dtype=self.torch_dtype
        )
        prefix_prompt = self.build_prompt(instruction, len(obs_images))
        prefix_ids = tokenizer_image_token(prefix_prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id

        scored: List[Dict] = []
        with torch.inference_mode():
            for action_id, candidate in enumerate(ALLOWED_ACTION_TEXTS):
                full_prompt = self.build_prompt_with_answer(instruction, len(obs_images), candidate)
                full_ids = tokenizer_image_token(full_prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
                labels = full_ids.clone()
                labels[: prefix_ids.shape[0]] = IGNORE_INDEX
                input_ids = full_ids.unsqueeze(0).to(self.device)
                attention_mask = input_ids.ne(pad_token_id)
                label_tensor = labels.unsqueeze(0).to(self.device)
                (
                    _,
                    position_ids,
                    prepared_attention_mask,
                    _,
                    inputs_embeds,
                    prepared_labels,
                ) = self.model.prepare_inputs_labels_for_multimodal(
                    input_ids,
                    None,
                    attention_mask,
                    None,
                    label_tensor,
                    image_tensor,
                )
                outputs = self.model.llm.forward(
                    input_ids=None,
                    attention_mask=prepared_attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds.to(self.model.dtype),
                    labels=None,
                    use_cache=False,
                    return_dict=True,
                )
                shift_logits = outputs.logits[:, :-1, :].contiguous()
                shift_labels = prepared_labels[:, 1:].contiguous()
                candidate_mask = shift_labels.ne(IGNORE_INDEX)
                if not bool(candidate_mask.any()):
                    raise RuntimeError(f"No candidate answer tokens were selected for action {action_id}")
                token_losses = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                    ignore_index=IGNORE_INDEX,
                ).view_as(shift_labels)
                selected_losses = token_losses[candidate_mask]
                scored.append(
                    {
                        "action_id": action_id,
                        "text": candidate,
                        "mean_nll": float(selected_losses.mean().cpu()),
                        "total_nll": float(selected_losses.sum().cpu()),
                        "num_tokens": int(selected_losses.numel()),
                    }
                )

        energies = torch.tensor([-row["mean_nll"] for row in scored], dtype=torch.float64)
        probabilities = torch.softmax(energies / self.candidate_temperature, dim=0).tolist()
        ranks = sorted(range(len(scored)), key=lambda index: scored[index]["mean_nll"])
        rank_by_action = {action_id: rank for rank, action_id in enumerate(ranks, 1)}
        for row, probability in zip(scored, probabilities):
            row["probability"] = round(float(probability), 10)
            row["rank"] = rank_by_action[row["action_id"]]
        return scored

    def predict_action_text(self, obs_images: List[Image.Image], instruction: str):
        """Compatibility helper for the one-shot smoke test.

        Closed-set scores are diagnostic only; unlike the removed fallback,
        they never replace malformed free-form generation.
        """

        predicted_text = self.generate_text(obs_images, instruction)
        candidate_scores = self.rank_action_candidates(obs_images, instruction) if self.score_action_candidates_enabled else []
        return predicted_text, False, candidate_scores

    @staticmethod
    def parse_action_text(text: str) -> Dict:
        s = text.strip().lower()

        # Match the action vocabulary and step quantization used by the native
        # NaVILA VLN-CE evaluator. Unknown text is deliberately not converted
        # into a movement; the real-robot client treats it as a safe stop.
        if re.search(r"\bstop\b", s, re.IGNORECASE):
            return {"action": "stop"}

        if re.search(r"\bis move forward\b", s, re.IGNORECASE):
            match = re.search(r"move forward (\d+) cm", s)
            distance_cm = int(match.group(1)) if match else 25
            if distance_cm % 25 != 0:
                distance_cm = min((25, 50, 75), key=lambda value: abs(value - distance_cm))
            return {"action": "move_forward", "meters": distance_cm / 100.0}

        if re.search(r"\bis turn left\b", s, re.IGNORECASE):
            match = re.search(r"turn left (\d+) degree", s)
            degrees = int(match.group(1)) if match else 15
            if degrees % 15 != 0:
                degrees = min((15, 30, 45), key=lambda value: abs(value - degrees))
            return {"action": "turn_left", "degrees": float(degrees)}

        if re.search(r"\bis turn right\b", s, re.IGNORECASE):
            match = re.search(r"turn right (\d+) degree", s)
            degrees = int(match.group(1)) if match else 15
            if degrees % 15 != 0:
                degrees = min((15, 30, 45), key=lambda value: abs(value - degrees))
            return {"action": "turn_right", "degrees": float(degrees)}

        return {"action": "unknown", "raw": text}

    @staticmethod
    def parsed_action_to_delta_actions(parsed: Dict) -> List[Dict]:
        action = parsed.get("action")
        if action == "stop":
            return []
        if action == "move_forward":
            meters = float(parsed.get("meters", 0.0))
            meters = max(0.0, min(meters, 2.0))
            return [{"dx": meters, "dy": 0.0, "dtheta": 0.0}]
        if action == "turn_left":
            deg = float(parsed.get("degrees", 15.0))
            return [{"dx": 0.0, "dy": 0.0, "dtheta": deg * 3.141592653589793 / 180.0}]
        if action == "turn_right":
            deg = float(parsed.get("degrees", 15.0))
            return [{"dx": 0.0, "dy": 0.0, "dtheta": -deg * 3.141592653589793 / 180.0}]
        return []

    async def handle_client(self, websocket):
        client_addr = websocket.remote_address
        logger.info("Client connected: %s", client_addr)

        try:
            async for message in websocket:
                try:
                    data = json.loads(message)
                    if data.get("type") == "ping":
                        await websocket.send(json.dumps({"type": "pong", "time": datetime.now().isoformat()}))
                        continue

                    if data.get("type") != "inference_request":
                        raise ValueError("Unknown message type")

                    t0 = time.time()
                    obs_images = self.collect_obs_images(data)
                    instruction = data.get("instruction") or data.get("meta", {}).get("instruction") or DEFAULT_INSTRUCTION

                    pred_text = self.generate_text(obs_images, instruction)
                    parsed = self.parse_action_text(pred_text)
                    delta_actions = self.parsed_action_to_delta_actions(parsed)
                    candidate_scores = []
                    shadow_decision = None
                    if self.score_action_candidates_enabled:
                        candidate_scores = self.rank_action_candidates(obs_images, instruction)
                    if self.policy_mode == "shadow" and self.q_ensemble is not None:
                        policy_state = candidate_scores_to_state(candidate_scores)
                        if policy_state is None:
                            raise RuntimeError("Candidate scores did not produce a complete 10-D shadow-policy state")
                        q_mean, q_std = evaluate_q_ensemble(self.q_ensemble, policy_state, self.device)
                        shadow_decision = build_shadow_decision(
                            policy_state,
                            q_mean,
                            q_std,
                            beta=self.value_beta,
                            uncertainty_penalty=self.uncertainty_penalty,
                            min_policy_probability=self.min_policy_probability,
                        )
                    latency_ms = int((time.time() - t0) * 1000)

                    response = {
                        "type": "inference_response",
                        "status": "success",
                        "inference_id": self.inference_count,
                        "predicted_text": pred_text,
                        "parsed_action": parsed,
                        "delta_actions": delta_actions,
                        "num_waypoints": len(delta_actions),
                        "is_stop": parsed.get("action") == "stop",
                        "policy_mode": self.policy_mode,
                        "latency_ms": latency_ms,
                    }
                    if candidate_scores:
                        response["candidate_scores"] = candidate_scores
                    if shadow_decision is not None:
                        response["shadow_decision"] = shadow_decision
                    self.inference_count += 1
                    await websocket.send(json.dumps(response, ensure_ascii=False))
                    logger.info(
                        "Done inference_id=%d, text=%s, policy_mode=%s, shadow=%s",
                        response["inference_id"],
                        pred_text,
                        self.policy_mode,
                        None if shadow_decision is None else shadow_decision["selected_action_text"],
                    )

                except Exception as e:
                    logger.exception("Request handling failed")
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "error",
                                "status": "failed",
                                "message": str(e),
                            },
                            ensure_ascii=False,
                        )
                    )

        except websockets.exceptions.ConnectionClosed:
            logger.info("Client disconnected: %s", client_addr)

    async def start(self):
        logger.info("=" * 68)
        logger.info("NaVILA inference service started")
        logger.info("Host: %s", self.host)
        logger.info("Port: %s", self.port)
        logger.info("Checkpoint: %s", self.model_path)
        logger.info("=" * 68)

        async with websockets.serve(self.handle_client, self.host, self.port, max_size=None):
            await asyncio.Future()


def parse_args():
    parser = argparse.ArgumentParser(description="NaVILA real-robot inference service")
    parser.add_argument(
        "--model-path",
        type=str,
        default="train_out/checkpoints/navila-8b-realnav-dog-marked-plus0629-sft/checkpoint-210",
        help="Path to NaVILA checkpoint",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-video-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--conv-mode", type=str, default="llama_3")
    parser.add_argument(
        "--disable-cache",
        action="store_true",
        help="Disable generation KV cache. Slower, but avoids some low-level fused-cache crashes.",
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="float16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
        help="Inference dtype.",
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default=None,
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Override LLM attention implementation. Use eager with float32 to avoid FlashAttention.",
    )
    parser.add_argument(
        "--score-action-candidates",
        action="store_true",
        help="Return fixed-order scores for all ten actions. Expensive; required for RL data and shadow mode.",
    )
    parser.add_argument("--candidate-temperature", type=float, default=1.0)
    parser.add_argument("--critic-checkpoint", type=str, default=None)
    parser.add_argument(
        "--policy-mode",
        choices=["generation", "shadow"],
        default="generation",
        help="Shadow only reports the critic decision; neither mode allows the critic to actuate the robot.",
    )
    parser.add_argument("--value-beta", type=float, default=0.5)
    parser.add_argument("--uncertainty-penalty", type=float, default=1.0)
    parser.add_argument("--min-policy-probability", type=float, default=0.02)
    return parser.parse_args()


def main():
    args = parse_args()
    service = NaVILAInferenceService(
        model_path=args.model_path,
        host=args.host,
        port=args.port,
        device=args.device,
        num_video_frames=args.num_video_frames,
        conv_mode=args.conv_mode,
        max_new_tokens=args.max_new_tokens,
        torch_dtype=parse_torch_dtype(args.torch_dtype),
        disable_cache=args.disable_cache,
        attn_implementation=args.attn_implementation,
        score_action_candidates=args.score_action_candidates,
        candidate_temperature=args.candidate_temperature,
        critic_checkpoint=args.critic_checkpoint,
        policy_mode=args.policy_mode,
        value_beta=args.value_beta,
        uncertainty_penalty=args.uncertainty_penalty,
        min_policy_probability=args.min_policy_probability,
    )
    try:
        asyncio.run(service.start())
    except KeyboardInterrupt:
        logger.info("Service interrupted by user")


if __name__ == "__main__":
    main()
