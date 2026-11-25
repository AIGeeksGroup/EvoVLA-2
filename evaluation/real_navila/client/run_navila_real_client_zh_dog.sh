#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
UNITREE_SDK_ROOT="${UNITREE_SDK_ROOT:-$REPO_ROOT/unitree0714/unitree_sdk2_python}"
if [[ ! -d "$UNITREE_SDK_ROOT/unitree_sdk2py" ]]; then
    echo "Unitree SDK package not found under: $UNITREE_SDK_ROOT" >&2
    exit 2
fi
export PYTHONPATH="$UNITREE_SDK_ROOT:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
DEFAULT_GO2_CAPTURE="$REPO_ROOT/go2_keyboard_step_capture.py"
if [[ ! -f "$DEFAULT_GO2_CAPTURE" ]]; then
    DEFAULT_GO2_CAPTURE="$REPO_ROOT/unitree0714/runtime/go2_keyboard_step_capture.py"
fi
export GO2_CAPTURE_MODULE="${GO2_CAPTURE_MODULE:-$DEFAULT_GO2_CAPTURE}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
PYTHON_BIN="${PYTHON:-python3}"

# Edit this instruction before each real-robot experiment.
DEFAULT_INSTRUCTION="Navigate from the window-side starting point to the table area and stop in front of it."
INSTRUCTION="${INSTRUCTION:-$DEFAULT_INSTRUCTION}"

ARGS=(
    evaluation/real_navila/client/navila_real_infer_client_zh_dog.py
    --interface "${INTERFACE:-eth0}"
    --mode "${MODE:-normal}"
    --server-host "${SERVER_HOST:-127.0.0.1}"
    --server-port "${SERVER_PORT:-8001}"
    --server-preflight-timeout "${SERVER_PREFLIGHT_TIMEOUT:-30}"
    --timeout-s "${TIMEOUT_S:-180}"
    --policy-version "${POLICY_VERSION:-checkpoint-300}"
    --num-video-frames "${NUM_VIDEO_FRAMES:-8}"
    --max-steps "${MAX_STEPS:-40}"
    --upright-timeout "${UPRIGHT_TIMEOUT:-3}"
    --max-roll-pitch-deg "${MAX_ROLL_PITCH_DEG:-25}"
    --max-same-turn "${MAX_SAME_TURN:-4}"
    --atomic-forward-m "${ATOMIC_FORWARD_M:-0.25}"
    --atomic-turn-deg "${ATOMIC_TURN_DEG:-15}"
    --forward-speed "${FORWARD_SPEED:-0.25}"
    --turn-speed "${TURN_SPEED:-0.45}"
    --min-forward-speed "${MIN_FORWARD_SPEED:-0.08}"
    --forward-slowdown-m "${FORWARD_SLOWDOWN_M:-0.12}"
    --min-turn-speed "${MIN_TURN_SPEED:-0.12}"
    --turn-slowdown-deg "${TURN_SLOWDOWN_DEG:-10}"
    --post-stop-settle "${POST_STOP_SETTLE:-0.12}"
    --distance-tolerance "${DISTANCE_TOLERANCE:-0.015}"
    --yaw-tolerance-deg "${YAW_TOLERANCE_DEG:-1.5}"
    --control-period "${CONTROL_PERIOD:-0.05}"
    --settle "${SETTLE:-0.2}"
    --run-dir "${RUN_DIR:-./runs_navila_go2_dog}"
)

[[ -n "$INSTRUCTION" ]] && ARGS+=(--instruction "$INSTRUCTION")
[[ "${CONFIRM_EACH_STEP:-1}" == "1" ]] && ARGS+=(--confirm-each-step)
[[ "${AUTO_START:-0}" == "1" ]] && ARGS+=(--auto-start)
[[ "${KEEP_CURRENT_MODE:-0}" == "1" ]] && ARGS+=(--keep-current-mode)
[[ "${NO_RESTORE_MODE:-0}" == "1" ]] && ARGS+=(--no-restore-mode)
[[ "${ALLOW_MODE_MISMATCH:-0}" == "1" ]] && ARGS+=(--allow-mode-mismatch)
[[ "${SKIP_UPRIGHT_CHECK:-0}" == "1" ]] && ARGS+=(--skip-upright-check)
[[ "${RL_LABEL_OUTCOME:-0}" == "1" ]] && ARGS+=(--label-episode-outcome)

echo "[Go2] UNITREE_SDK_ROOT=$UNITREE_SDK_ROOT"
echo "[Go2] RL logging is always on; RL_LABEL_OUTCOME=${RL_LABEL_OUTCOME:-0}. Shadow critic never controls the robot."
if ! "$PYTHON_BIN" -c "import cyclonedds, websockets, PIL; from unitree_sdk2py.go2.sport.sport_client import SportClient"; then
    echo "Go2 client preflight failed. Use a robot-client Python environment with cyclonedds==0.10.2," >&2
    echo "websockets, Pillow, and the local unitree_sdk2_python package available." >&2
    echo "No DDS channel was initialized and no motion command was sent." >&2
    exit 3
fi
"$PYTHON_BIN" "${ARGS[@]}"
