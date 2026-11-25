#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INPUT_ROOT="${INPUT_ROOT:-dataset/navigation_raw_data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-dataset/NaVILA-RealNav}"
LABEL_MODE="${LABEL_MODE:-target_motion}"
IMAGE_MODE="${IMAGE_MODE:-symlink}"
INSTRUCTION_TEXT="${INSTRUCTION_TEXT:-Navigate to the cabinet and stop in front of it.}"

python3 "${REPO_ROOT}/scripts/convert_realnav_to_navila_vlnce.py" \
    --input_root "${INPUT_ROOT}" \
    --output_root "${OUTPUT_ROOT}" \
    --history_len "${HISTORY_LEN:-8}" \
    --sample_stride "${SAMPLE_STRIDE:-3}" \
    --label_mode "${LABEL_MODE}" \
    --horizon_steps "${HORIZON_STEPS:-5}" \
    --max_future_steps "${MAX_FUTURE_STEPS:-40}" \
    --forward_targets_m "${FORWARD_TARGETS_M:-0.25,0.50,0.75}" \
    --turn_targets_deg "${TURN_TARGETS_DEG:-15,30,45}" \
    --forward_match_tol "${FORWARD_MATCH_TOL:-0.08}" \
    --turn_match_tol "${TURN_MATCH_TOL:-8.0}" \
    --stop_dist "${STOP_DIST:-0.35}" \
    --turn_deg "${TURN_DEG:-12.0}" \
    --max_lateral_m "${MAX_LATERAL_M:-0.20}" \
    --backward_tol "${BACKWARD_TOL:--0.05}" \
    --dedupe_stop_stride "${DEDUPE_STOP_STRIDE:-15}" \
    --image_mode "${IMAGE_MODE}" \
    --instruction_text "${INSTRUCTION_TEXT}"
