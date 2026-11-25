#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
DEFAULT_GO2_CAPTURE="$REPO_ROOT/go2_keyboard_step_capture.py"
if [[ ! -f "$DEFAULT_GO2_CAPTURE" ]]; then
    DEFAULT_GO2_CAPTURE="$REPO_ROOT/unitree0714/runtime/go2_keyboard_step_capture.py"
fi
export GO2_CAPTURE_MODULE="${GO2_CAPTURE_MODULE:-$DEFAULT_GO2_CAPTURE}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
PYTHON_BIN="${PYTHON:-python3}"

ARGS=(
    unitree0714/navila_real_infer_client_zh_dog.py
    --interface "${INTERFACE:-eth0}"
    --mode "${MODE:-normal}"
    --server-host "${SERVER_HOST:?Set SERVER_HOST to the NaVILA inference-server IP}"
    --server-port "${SERVER_PORT:-8001}"
    --server-preflight-timeout "${SERVER_PREFLIGHT_TIMEOUT:-30}"
    --timeout-s "${TIMEOUT_S:-180}"
    --num-video-frames "${NUM_VIDEO_FRAMES:-8}"
    --max-steps "${MAX_STEPS:-40}"
    --upright-timeout "${UPRIGHT_TIMEOUT:-3}"
    --max-roll-pitch-deg "${MAX_ROLL_PITCH_DEG:-25}"
    --atomic-forward-m "${ATOMIC_FORWARD_M:-0.25}"
    --atomic-turn-deg "${ATOMIC_TURN_DEG:-15}"
    --forward-speed "${FORWARD_SPEED:-0.25}"
    --turn-speed "${TURN_SPEED:-0.45}"
    --distance-tolerance "${DISTANCE_TOLERANCE:-0.015}"
    --yaw-tolerance-deg "${YAW_TOLERANCE_DEG:-1.5}"
    --control-period "${CONTROL_PERIOD:-0.05}"
    --settle "${SETTLE:-0.2}"
    --run-dir "${RUN_DIR:-./runs_navila_go2_dog}"
)

[[ -n "${INSTRUCTION:-}" ]] && ARGS+=(--instruction "$INSTRUCTION")
[[ "${CONFIRM_EACH_STEP:-1}" == "1" ]] && ARGS+=(--confirm-each-step)
[[ "${AUTO_START:-0}" == "1" ]] && ARGS+=(--auto-start)
[[ "${KEEP_CURRENT_MODE:-0}" == "1" ]] && ARGS+=(--keep-current-mode)
[[ "${NO_RESTORE_MODE:-0}" == "1" ]] && ARGS+=(--no-restore-mode)
[[ "${ALLOW_MODE_MISMATCH:-0}" == "1" ]] && ARGS+=(--allow-mode-mismatch)
[[ "${SKIP_UPRIGHT_CHECK:-0}" == "1" ]] && ARGS+=(--skip-upright-check)

"$PYTHON_BIN" "${ARGS[@]}"
