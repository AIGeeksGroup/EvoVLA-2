#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_ROOT="${INPUT_ROOT:-${REPO_ROOT}/data_dog/0629}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/data_dog/NaVILA-RealNav-Dog}"

ARGS=(
    "${REPO_ROOT}/scripts/convert_realnav_to_navila_vlnce_dog.py"
    --input_root "${INPUT_ROOT}"
    --output_root "${OUTPUT_ROOT}"
    --num_video_frames "${NUM_VIDEO_FRAMES:-8}"
    --chunk_policy "${CHUNK_POLICY:-balanced}"
    --image_mode "${IMAGE_MODE:-symlink}"
    --forward_tolerance_m "${FORWARD_TOLERANCE_M:-0.06}"
    --forward_max_abs_yaw_deg "${FORWARD_MAX_ABS_YAW_DEG:-8.0}"
    --turn_tolerance_deg "${TURN_TOLERANCE_DEG:-5.0}"
    --turn_max_abs_forward_m "${TURN_MAX_ABS_FORWARD_M:-0.10}"
)

if [[ -n "${INSTRUCTION_MAP:-}" ]]; then
    ARGS+=(--instruction_map "${INSTRUCTION_MAP}")
fi
if [[ -n "${INSTRUCTION_TEXT:-}" ]]; then
    ARGS+=(--instruction_text "${INSTRUCTION_TEXT}")
fi
if [[ "${INCLUDE_TIMED_OUT:-0}" == "1" ]]; then
    ARGS+=(--include_timed_out)
fi

python3 "${ARGS[@]}"
