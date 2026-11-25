#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

ANNOTATIONS="${ANNOTATIONS:-$REPO_ROOT/dataset/data_dog/NaVILA-RealNav-Dog-Marked-Plus0629/annotations.json}"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${SERVER_PORT:-8001}"
SERVER_PREFLIGHT_TIMEOUT="${SERVER_PREFLIGHT_TIMEOUT:-30}"
TIMEOUT_S="${TIMEOUT_S:-120}"
NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES:-8}"
HISTORY_MODE="${HISTORY_MODE:-annotation}"
START_INDEX="${START_INDEX:-0}"
LIMIT="${LIMIT:-1}"
INDICES="${INDICES:-}"
TOP_TASKS="${TOP_TASKS:-0}"
VIDEO_ID="${VIDEO_ID:-}"
TASK_CONTAINS="${TASK_CONTAINS:-}"
RUN_DIR="${RUN_DIR:-./runs_navila_replay_dog}"
DRY_RUN="${DRY_RUN:-0}"
NO_SAVE_IMAGES="${NO_SAVE_IMAGES:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"
STOP_AFTER_FIRST_MISMATCH_PER_VIDEO="${STOP_AFTER_FIRST_MISMATCH_PER_VIDEO:-0}"
ALLOW_EQUIVALENT_ACTION_PREFIX="${ALLOW_EQUIVALENT_ACTION_PREFIX:-0}"
PYTHON_BIN="${PYTHON:-python3}"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

ARGS=(
    evaluation/real_navila/client/replay_dataset_ws_client_dog.py
    --annotations "$ANNOTATIONS"
    --server-host "$SERVER_HOST"
    --server-port "$SERVER_PORT"
    --server-preflight-timeout "$SERVER_PREFLIGHT_TIMEOUT"
    --timeout-s "$TIMEOUT_S"
    --num-video-frames "$NUM_VIDEO_FRAMES"
    --history-mode "$HISTORY_MODE"
    --start-index "$START_INDEX"
    --limit "$LIMIT"
    --top-tasks "$TOP_TASKS"
    --run-dir "$RUN_DIR"
)

[[ -n "$INDICES" ]] && ARGS+=(--indices "$INDICES")
[[ -n "$VIDEO_ID" ]] && ARGS+=(--video-id "$VIDEO_ID")
[[ -n "$TASK_CONTAINS" ]] && ARGS+=(--task-contains "$TASK_CONTAINS")
[[ "$DRY_RUN" == "1" ]] && ARGS+=(--dry-run)
[[ "$NO_SAVE_IMAGES" == "1" ]] && ARGS+=(--no-save-images)
[[ "$STOP_ON_ERROR" == "1" ]] && ARGS+=(--stop-on-error)
[[ "$STOP_AFTER_FIRST_MISMATCH_PER_VIDEO" == "1" ]] && ARGS+=(--stop-after-first-mismatch-per-video)
[[ "$ALLOW_EQUIVALENT_ACTION_PREFIX" == "1" ]] && ARGS+=(--allow-equivalent-action-prefix)

echo "[NaVILA replay] ANNOTATIONS=$ANNOTATIONS"
echo "[NaVILA replay] SERVER=ws://$SERVER_HOST:$SERVER_PORT HISTORY_MODE=$HISTORY_MODE LIMIT=$LIMIT TOP_TASKS=$TOP_TASKS INDICES=${INDICES:-<range>}"
echo "[NaVILA replay] PYTHONNOUSERSITE=$PYTHONNOUSERSITE"
echo "[NaVILA replay] PYTHON=$PYTHON_BIN"

"$PYTHON_BIN" "${ARGS[@]}"
