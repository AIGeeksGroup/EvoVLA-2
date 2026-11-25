#!/bin/bash

# Build offline real-robot SSRL artifacts for NaVILA Go2 navigation.
#
# Default behavior only builds data:
#   bash scripts/run_realnav_ssrl_dog.sh
#
# Optional training on the filtered high-reward SFT data:
#   TRAIN=1 CUDA_VISIBLE_DEVICES=0 GPUS_PER_NODE=1 RUN_IN_BACKGROUND=0 bash scripts/run_realnav_ssrl_dog.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN=${PYTHON_BIN:-python}
SOURCE_DATA_ROOT=${SOURCE_DATA_ROOT:-$REPO_ROOT/dataset/data_dog/NaVILA-RealNav-Dog-Marked-Plus0629}
RAW_SESSIONS_ROOT=${RAW_SESSIONS_ROOT:-$REPO_ROOT/dataset/data_dog}
OUTPUT_ROOT=${OUTPUT_ROOT:-$REPO_ROOT/dataset/data_dog/NaVILA-RealNav-Dog-Marked-Plus0629-SSRL}
IMAGE_MODE=${IMAGE_MODE:-symlink}
MIN_REWARD_FOR_SFT=${MIN_REWARD_FOR_SFT:-0.75}
TOP_FRACTION=${TOP_FRACTION:-1.0}
MIN_PAIR_CHOSEN_REWARD=${MIN_PAIR_CHOSEN_REWARD:-0.75}
PLAN_CONDITIONED_PROMPT=${PLAN_CONDITIONED_PROMPT:-1}
# A model stop is not task success unless target/handoff verification says so.
ASSUME_TERMINAL_STOP_SUCCESS=${ASSUME_TERMINAL_STOP_SUCCESS:-0}
WRITE_LABEL_TEMPLATES=${WRITE_LABEL_TEMPLATES:-1}
TRAIN=${TRAIN:-0}

EXTRA_ARGS=()
if [[ -n "${SESSION_PLAN_MAP:-}" ]]; then
    EXTRA_ARGS+=(--session_plan_map "$SESSION_PLAN_MAP")
fi
if [[ -n "${STAGE_LABEL_MAP:-}" ]]; then
    EXTRA_ARGS+=(--stage_label_map "$STAGE_LABEL_MAP")
fi
if [[ -n "${DEFAULT_GROUND_PLAN:-}" ]]; then
    EXTRA_ARGS+=(--default_ground_plan "$DEFAULT_GROUND_PLAN")
fi

if [[ "$PLAN_CONDITIONED_PROMPT" == "1" ]]; then
    PLAN_FLAG=(--plan_conditioned_prompt)
else
    PLAN_FLAG=(--no-plan_conditioned_prompt)
fi

if [[ "$ASSUME_TERMINAL_STOP_SUCCESS" == "1" ]]; then
    STOP_FLAG=(--assume_terminal_stop_success)
else
    STOP_FLAG=(--no-assume_terminal_stop_success)
fi

if [[ "$WRITE_LABEL_TEMPLATES" == "1" ]]; then
    TEMPLATE_FLAG=(--write_label_templates)
else
    TEMPLATE_FLAG=(--no-write_label_templates)
fi

"$PYTHON_BIN" scripts/build_realnav_ssrl_dog.py \
    --source_data_root "$SOURCE_DATA_ROOT" \
    --raw_sessions_root "$RAW_SESSIONS_ROOT" \
    --output_root "$OUTPUT_ROOT" \
    --image_mode "$IMAGE_MODE" \
    --min_reward_for_sft "$MIN_REWARD_FOR_SFT" \
    --top_fraction "$TOP_FRACTION" \
    --min_pair_chosen_reward "$MIN_PAIR_CHOSEN_REWARD" \
    "${PLAN_FLAG[@]}" \
    "${STOP_FLAG[@]}" \
    "${TEMPLATE_FLAG[@]}" \
    "${EXTRA_ARGS[@]}"

echo "[SSRL] Data is ready under: $OUTPUT_ROOT"
echo "[SSRL] To train with existing NaVILA SFT code, use REALNAV_DATA_ROOT=$OUTPUT_ROOT/sft_high_reward"

if [[ "$TRAIN" == "1" ]]; then
    export REALNAV_DATA_ROOT="$OUTPUT_ROOT/sft_high_reward"
    export FULL_FINETUNE=${FULL_FINETUNE:-0}
    export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-3}
    export OUTPUT=${OUTPUT:-train_out/checkpoints/navila-8b-realnav-dog-ssrl-sft}
    echo "[SSRL] Launching SFT on high-reward SSRL data"
    echo "[SSRL] REALNAV_DATA_ROOT=$REALNAV_DATA_ROOT"
    echo "[SSRL] OUTPUT=$OUTPUT"
    bash scripts/train/sft_8frames_realnav_dog.sh
fi
