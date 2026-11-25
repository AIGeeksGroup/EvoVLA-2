#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ANN_PATH="${ANN_PATH:-dataset/data_dog/NaVILA-RealNav-Dog/annotations.json}"
IMAGE_ROOT="${IMAGE_ROOT:-dataset/data_dog/NaVILA-RealNav-Dog/train}"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${SERVER_PORT:-8001}"
TIMEOUT_S="${TIMEOUT_S:-120}"
START_INDEX="${START_INDEX:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-10}"
NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES:-8}"
SAVE_JSON="${SAVE_JSON:-}"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ARGS=(
    evaluation/real_navila/navila_dataset_ws_test_dog.py
    --ann-path "$ANN_PATH"
    --image-root "$IMAGE_ROOT"
    --server-host "$SERVER_HOST"
    --server-port "$SERVER_PORT"
    --timeout-s "$TIMEOUT_S"
    --start-index "$START_INDEX"
    --num-samples "$NUM_SAMPLES"
    --num-video-frames "$NUM_VIDEO_FRAMES"
)

if [[ -n "$SAVE_JSON" ]]; then
    ARGS+=(--save-json "$SAVE_JSON")
fi

python "${ARGS[@]}"
