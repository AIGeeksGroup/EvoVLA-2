#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ROBOT_IP="${ROBOT_IP:-192.168.11.200}"
CAMERA_SN="${CAMERA_SN:-233522073186}"
CAMERA_RESOLUTION="${CAMERA_RESOLUTION:-1280,720,30}"
FRAME_IS_BGR="${FRAME_IS_BGR:-0}"

SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${SERVER_PORT:-8001}"
TIMEOUT_S="${TIMEOUT_S:-120}"

INSTRUCTION="${INSTRUCTION:-}"
NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES:-8}"
MAX_STEPS="${MAX_STEPS:-40}"
CONFIRM_EACH_STEP="${CONFIRM_EACH_STEP:-0}"
RUN_DIR="${RUN_DIR:-./runs_navila}"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ARGS=(
    evaluation/real_navila/navila_real_infer_client_zh.py
    --robot-ip "$ROBOT_IP"
    --camera-sn "$CAMERA_SN"
    --camera-resolution "$CAMERA_RESOLUTION"
    --server-host "$SERVER_HOST"
    --server-port "$SERVER_PORT"
    --timeout-s "$TIMEOUT_S"
    --num-video-frames "$NUM_VIDEO_FRAMES"
    --max-steps "$MAX_STEPS"
    --run-dir "$RUN_DIR"
)

if [[ "$FRAME_IS_BGR" == "1" ]]; then
    ARGS+=(--frame-is-bgr)
fi

if [[ "$CONFIRM_EACH_STEP" == "1" ]]; then
    ARGS+=(--confirm-each-step)
fi

if [[ -n "$INSTRUCTION" ]]; then
    ARGS+=(--instruction "$INSTRUCTION")
fi

python "${ARGS[@]}"
