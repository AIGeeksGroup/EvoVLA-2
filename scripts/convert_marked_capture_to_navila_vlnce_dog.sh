#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

INPUT_ROOT="${INPUT_ROOT:-${REPO_ROOT}/data_dog/marked_capture}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/data_dog/NaVILA-RealNav-Dog-Marked}"
LABEL_MAP="${LABEL_MAP:-${REPO_ROOT}/data_dog/marked_capture_review/label_map_0703_auto.json}"
IMAGE_MODE="${IMAGE_MODE:-symlink}"
MAX_ATOMIC_STEPS="${MAX_ATOMIC_STEPS:-3}"

python scripts/convert_marked_capture_to_navila_vlnce_dog.py \
  --input_root "${INPUT_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --label_map "${LABEL_MAP}" \
  --image_mode "${IMAGE_MODE}" \
  --max_atomic_steps "${MAX_ATOMIC_STEPS}"
