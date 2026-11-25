#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-train_out/checkpoints/navila-8b-realnav-sft/checkpoint-1600}"
SERVICE_HOST="${SERVICE_HOST:-${SERVER_HOST:-127.0.0.1}}"
PORT="${PORT:-8001}"
DEVICE="${DEVICE:-cuda:0}"
NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
CONV_MODE="${CONV_MODE:-llama_3}"
TORCH_DTYPE="${TORCH_DTYPE:-float16}"

ARGS=(
    --model-path "$MODEL_PATH"
    --host "$SERVICE_HOST"
    --port "$PORT"
    --device "$DEVICE"
    --num-video-frames "$NUM_VIDEO_FRAMES"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --conv-mode "$CONV_MODE"
    --torch-dtype "$TORCH_DTYPE"
)

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

python -m evaluation.real_navila.navila_infer_service "${ARGS[@]}"
