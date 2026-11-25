#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-train_out/checkpoints/navila-posttrain-realnav-dog-combined0813-4gpu/best_model_1}"
SERVICE_HOST="${SERVICE_HOST:-${SERVER_HOST:-127.0.0.1}}"
PORT="${PORT:-8001}"
DEVICE="${DEVICE:-cuda:0}"
NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
CONV_MODE="${CONV_MODE:-llama_3}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
DISABLE_CACHE="${DISABLE_CACHE:-0}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
SCORE_ACTION_CANDIDATES="${SCORE_ACTION_CANDIDATES:-0}"
CANDIDATE_TEMPERATURE="${CANDIDATE_TEMPERATURE:-1.0}"
POLICY_MODE="${POLICY_MODE:-generation}"
CRITIC_CHECKPOINT="${CRITIC_CHECKPOINT:-}"
VALUE_BETA="${VALUE_BETA:-0.5}"
UNCERTAINTY_PENALTY="${UNCERTAINTY_PENALTY:-1.0}"
MIN_POLICY_PROBABILITY="${MIN_POLICY_PROBABILITY:-0.02}"
PYTHON_BIN="${PYTHON:-python}"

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

if [[ "$DISABLE_CACHE" == "1" ]]; then
    ARGS+=(--disable-cache)
fi

if [[ -n "$ATTN_IMPLEMENTATION" ]]; then
    ARGS+=(--attn-implementation "$ATTN_IMPLEMENTATION")
fi

if [[ "$SCORE_ACTION_CANDIDATES" == "1" ]]; then
    ARGS+=(--score-action-candidates)
fi
ARGS+=(
    --candidate-temperature "$CANDIDATE_TEMPERATURE"
    --policy-mode "$POLICY_MODE"
    --value-beta "$VALUE_BETA"
    --uncertainty-penalty "$UNCERTAINTY_PENALTY"
    --min-policy-probability "$MIN_POLICY_PROBABILITY"
)
if [[ -n "$CRITIC_CHECKPOINT" ]]; then
    ARGS+=(--critic-checkpoint "$CRITIC_CHECKPOINT")
fi

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset LD_LIBRARY_PATH
export TRANSFORMERS_NO_TF="${TRANSFORMERS_NO_TF:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
export TF_ENABLE_ONEDNN_OPTS="${TF_ENABLE_ONEDNN_OPTS:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/navila_matplotlib}"

echo "[NaVILA] MODEL_PATH=$MODEL_PATH"
echo "[NaVILA] DEVICE=$DEVICE PORT=$PORT HOST=$SERVICE_HOST"
echo "[NaVILA] TORCH_DTYPE=$TORCH_DTYPE DISABLE_CACHE=$DISABLE_CACHE"
echo "[NaVILA] ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-checkpoint/default}"
echo "[NaVILA] POLICY_MODE=$POLICY_MODE SCORE_ACTION_CANDIDATES=$SCORE_ACTION_CANDIDATES"
echo "[NaVILA] CRITIC_CHECKPOINT=${CRITIC_CHECKPOINT:-none}"
echo "[NaVILA] PYTHONNOUSERSITE=$PYTHONNOUSERSITE"
echo "[NaVILA] PYTHON=$PYTHON_BIN"

"$PYTHON_BIN" -m evaluation.real_navila.navila_infer_service "${ARGS[@]}"
