#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
QWEN_MODEL="${QWEN_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/generate_ground_plan.py" \
  --model "${QWEN_MODEL}" \
  --device cuda:0 \
  "$@"
