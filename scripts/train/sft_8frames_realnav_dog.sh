#!/bin/bash

# Default: one node, GPUs 0/1/3/7, full fine-tuning, background execution.
# Usage: bash scripts/train/sft_8frames_realnav_dog.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

OUTPUT=${OUTPUT:-train_out/checkpoints/navila-posttrain-realnav-dog-combined0813-4gpu}
MODEL_PATH=${MODEL_PATH:-checkpoints/navila}
REALNAV_DATA_ROOT=${REALNAV_DATA_ROOT:-dataset/data_dog/NaVILA-RealNav-Dog-Combined-Cleaned-20260813}
LOG_ROOT=${LOG_ROOT:-logs/dog/navila-posttrain-combined0813-4gpu}
RUN_IN_BACKGROUND=${RUN_IN_BACKGROUND:-1}
FULL_FINETUNE=${FULL_FINETUNE:-1}
n_node=${n_node:-1}
CURRENT_RANK=${CURRENT_RANK:-0}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,3,7}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_PORT=${MASTER_PORT:-29572}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE:-1}
TARGET_GLOBAL_BATCH_SIZE=${TARGET_GLOBAL_BATCH_SIZE:-24}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048}
NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-60}
SAVE_STRATEGY=${SAVE_STRATEGY:-epoch}
# Disable Trainer's "latest N" rotation. The monitor below keeps the two
# completed epoch checkpoints with the lowest epoch-window mean train loss.
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-0}
SAVE_ONLY_MODEL=${SAVE_ONLY_MODEL:-True}
BEST_CHECKPOINT_MONITOR=${BEST_CHECKPOINT_MONITOR:-1}
BEST_CHECKPOINT_KEEP=${BEST_CHECKPOINT_KEEP:-2}
BEST_CHECKPOINT_SCORE_MODE=${BEST_CHECKPOINT_SCORE_MODE:-window_mean}
BEST_CHECKPOINT_POLL_SECONDS=${BEST_CHECKPOINT_POLL_SECONDS:-60}
LEARNING_RATE=${LEARNING_RATE:-2e-5}
export CUDA_VISIBLE_DEVICES
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}

if [[ -z "${GRADIENT_ACCUMULATION_STEPS:-}" ]]; then
    denom=$((n_node * GPUS_PER_NODE * PER_DEVICE_TRAIN_BATCH_SIZE))
    if (( denom <= 0 )); then
        echo "[ERROR] Invalid batch denominator: n_node=$n_node GPUS_PER_NODE=$GPUS_PER_NODE PER_DEVICE_TRAIN_BATCH_SIZE=$PER_DEVICE_TRAIN_BATCH_SIZE"
        exit 1
    fi
    if (( TARGET_GLOBAL_BATCH_SIZE % denom != 0 )); then
        echo "[ERROR] TARGET_GLOBAL_BATCH_SIZE=$TARGET_GLOBAL_BATCH_SIZE is not divisible by n_node*GPUS_PER_NODE*PER_DEVICE_TRAIN_BATCH_SIZE=$denom"
        echo "[ERROR] Set GRADIENT_ACCUMULATION_STEPS manually or choose a divisible TARGET_GLOBAL_BATCH_SIZE."
        exit 1
    fi
    GRADIENT_ACCUMULATION_STEPS=$((TARGET_GLOBAL_BATCH_SIZE / denom))
fi
GLOBAL_BATCH_SIZE=$((n_node * GPUS_PER_NODE * PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))

if [[ ! -s "$REALNAV_DATA_ROOT/annotations.json" ]]; then
    echo "[ERROR] Missing or empty dataset: $REALNAV_DATA_ROOT/annotations.json"
    echo "[ERROR] Build it first with: INSTRUCTION_TEXT='...' bash scripts/convert_realnav_to_navila_vlnce_dog.sh"
    exit 1
fi

DATASET_EXAMPLES=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1], "r", encoding="utf-8"))))' "$REALNAV_DATA_ROOT/annotations.json")
if (( DATASET_EXAMPLES <= 0 )); then
    echo "[ERROR] Empty dataset: $REALNAV_DATA_ROOT/annotations.json"
    exit 1
fi
# This is the loss-smoothing window for checkpoint ranking. LongVILA produced
# floor(N/global_batch) optimizer steps per epoch on the previous dog run.
STEPS_PER_EPOCH=$((DATASET_EXAMPLES / GLOBAL_BATCH_SIZE))
if (( STEPS_PER_EPOCH < 1 )); then
    STEPS_PER_EPOCH=1
fi

export WANDB_BASE_URL="https://api.wandb.ai"
export WANDB_PROJECT="${WANDB_PROJECT:-navila_real_dog_combined0813}"
export WANDB_MODE="${WANDB_MODE:-online}"
REPORT_TO=${REPORT_TO:-none}

if [[ "$REPORT_TO" == "wandb" && "${WANDB_MODE}" != "offline" && -z "${WANDB_API_KEY:-}" ]]; then
    echo "[ERROR] REPORT_TO=wandb with WANDB_MODE=$WANDB_MODE requires WANDB_API_KEY."
    exit 1
fi

LOG_FILE=${LOG_FILE:-$LOG_ROOT/realnav_dog_train_$(date +%Y%m%d_%H%M%S).log}

if [[ "$RUN_IN_BACKGROUND" == "1" && -z "${NAVILA_BG_LAUNCHED:-}" ]]; then
    mkdir -p "$LOG_ROOT"
    echo "[NaVILA] Launching background training"
    echo "[NaVILA] Log file: $LOG_FILE"
    nohup env \
        NAVILA_BG_LAUNCHED=1 \
        OUTPUT="$OUTPUT" \
        MODEL_PATH="$MODEL_PATH" \
        REALNAV_DATA_ROOT="$REALNAV_DATA_ROOT" \
        LOG_ROOT="$LOG_ROOT" \
        LOG_FILE="$LOG_FILE" \
        RUN_IN_BACKGROUND=1 \
        FULL_FINETUNE="$FULL_FINETUNE" \
        n_node="$n_node" \
        GPUS_PER_NODE="$GPUS_PER_NODE" \
        MASTER_PORT="$MASTER_PORT" \
        MASTER_ADDR="$MASTER_ADDR" \
        CURRENT_RANK="$CURRENT_RANK" \
        PER_DEVICE_TRAIN_BATCH_SIZE="$PER_DEVICE_TRAIN_BATCH_SIZE" \
        TARGET_GLOBAL_BATCH_SIZE="$TARGET_GLOBAL_BATCH_SIZE" \
        GRADIENT_ACCUMULATION_STEPS="$GRADIENT_ACCUMULATION_STEPS" \
        MODEL_MAX_LENGTH="$MODEL_MAX_LENGTH" \
        NUM_TRAIN_EPOCHS="$NUM_TRAIN_EPOCHS" \
        SAVE_STRATEGY="$SAVE_STRATEGY" \
        SAVE_TOTAL_LIMIT="$SAVE_TOTAL_LIMIT" \
        SAVE_ONLY_MODEL="$SAVE_ONLY_MODEL" \
        BEST_CHECKPOINT_MONITOR="$BEST_CHECKPOINT_MONITOR" \
        BEST_CHECKPOINT_KEEP="$BEST_CHECKPOINT_KEEP" \
        BEST_CHECKPOINT_SCORE_MODE="$BEST_CHECKPOINT_SCORE_MODE" \
        BEST_CHECKPOINT_POLL_SECONDS="$BEST_CHECKPOINT_POLL_SECONDS" \
        LEARNING_RATE="$LEARNING_RATE" \
        CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
        PYTHONNOUSERSITE="$PYTHONNOUSERSITE" \
        WANDB_BASE_URL="$WANDB_BASE_URL" \
        WANDB_PROJECT="$WANDB_PROJECT" \
        WANDB_MODE="$WANDB_MODE" \
        REPORT_TO="$REPORT_TO" \
        bash "$0" > "$LOG_FILE" 2>&1 < /dev/null &
    echo "[NaVILA] Background PID: $!"
    exit 0
fi

# Low-memory defaults.
# Set FULL_FINETUNE=1 to tune language + vision + projector.
if [[ "$FULL_FINETUNE" == "1" ]]; then
    TUNE_LANGUAGE_MODEL=True
    TUNE_VISION_TOWER=True
    TUNE_MM_PROJECTOR=True
else
    TUNE_LANGUAGE_MODEL=False
    TUNE_VISION_TOWER=False
    TUNE_MM_PROJECTOR=True
fi

# Ensure repo root is discoverable for python imports when launched by torchrun.
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export REALNAV_DATA_ROOT

echo "[NaVILA] ===== RealNav training config ====="
echo "[NaVILA] OUTPUT=$OUTPUT"
echo "[NaVILA] MODEL_PATH=$MODEL_PATH"
echo "[NaVILA] REALNAV_DATA_ROOT=$REALNAV_DATA_ROOT"
echo "[NaVILA] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "[NaVILA] n_node=$n_node"
echo "[NaVILA] GPUS_PER_NODE=$GPUS_PER_NODE"
echo "[NaVILA] MASTER_ADDR=$MASTER_ADDR"
echo "[NaVILA] MASTER_PORT=$MASTER_PORT"
echo "[NaVILA] CURRENT_RANK=$CURRENT_RANK"
echo "[NaVILA] FULL_FINETUNE=$FULL_FINETUNE"
echo "[NaVILA] TUNE_LANGUAGE_MODEL=$TUNE_LANGUAGE_MODEL"
echo "[NaVILA] TUNE_VISION_TOWER=$TUNE_VISION_TOWER"
echo "[NaVILA] TUNE_MM_PROJECTOR=$TUNE_MM_PROJECTOR"
echo "[NaVILA] PER_DEVICE_TRAIN_BATCH_SIZE=$PER_DEVICE_TRAIN_BATCH_SIZE"
echo "[NaVILA] TARGET_GLOBAL_BATCH_SIZE=$TARGET_GLOBAL_BATCH_SIZE"
echo "[NaVILA] GRADIENT_ACCUMULATION_STEPS=$GRADIENT_ACCUMULATION_STEPS"
echo "[NaVILA] GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE"
echo "[NaVILA] DATASET_EXAMPLES=$DATASET_EXAMPLES"
echo "[NaVILA] STEPS_PER_EPOCH=$STEPS_PER_EPOCH"
echo "[NaVILA] MODEL_MAX_LENGTH=$MODEL_MAX_LENGTH"
echo "[NaVILA] NUM_TRAIN_EPOCHS=$NUM_TRAIN_EPOCHS"
echo "[NaVILA] SAVE_STRATEGY=$SAVE_STRATEGY"
echo "[NaVILA] SAVE_TOTAL_LIMIT=$SAVE_TOTAL_LIMIT"
echo "[NaVILA] SAVE_ONLY_MODEL=$SAVE_ONLY_MODEL"
echo "[NaVILA] BEST_CHECKPOINT_MONITOR=$BEST_CHECKPOINT_MONITOR"
echo "[NaVILA] BEST_CHECKPOINT_KEEP=$BEST_CHECKPOINT_KEEP"
echo "[NaVILA] BEST_CHECKPOINT_SCORE_MODE=$BEST_CHECKPOINT_SCORE_MODE"
echo "[NaVILA] LEARNING_RATE=$LEARNING_RATE"
echo "[NaVILA] WANDB_PROJECT=$WANDB_PROJECT"
echo "[NaVILA] WANDB_MODE=$WANDB_MODE"
echo "[NaVILA] REPORT_TO=$REPORT_TO"
echo "[NaVILA] PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
echo "[NaVILA] ==================================="

BEST_MONITOR_PID=""
BEST_MONITOR_LOG="$LOG_ROOT/checkpoint_best2_monitor.log"
BEST_MONITOR_STATE="$OUTPUT/checkpoint_best2_state.json"
cleanup_best_monitor() {
    if [[ -n "$BEST_MONITOR_PID" ]] && kill -0 "$BEST_MONITOR_PID" 2>/dev/null; then
        kill "$BEST_MONITOR_PID" 2>/dev/null || true
        wait "$BEST_MONITOR_PID" 2>/dev/null || true
    fi
}
trap cleanup_best_monitor EXIT

if [[ "$BEST_CHECKPOINT_MONITOR" == "1" ]]; then
    mkdir -p "$OUTPUT" "$LOG_ROOT"
    python scripts/monitor_best_checkpoints.py \
        --ckpt-dir "$OUTPUT" \
        --train-log "$LOG_FILE" \
        --keep "$BEST_CHECKPOINT_KEEP" \
        --save-steps "$STEPS_PER_EPOCH" \
        --score-mode "$BEST_CHECKPOINT_SCORE_MODE" \
        --poll-seconds "$BEST_CHECKPOINT_POLL_SECONDS" \
        --monitor-log "$BEST_MONITOR_LOG" \
        --state-path "$BEST_MONITOR_STATE" &
    BEST_MONITOR_PID=$!
    echo "[NaVILA] Best-checkpoint monitor PID: $BEST_MONITOR_PID"
    echo "[NaVILA] Best-checkpoint monitor log: $BEST_MONITOR_LOG"
fi

set +e
torchrun --nnodes=$n_node --nproc_per_node=$GPUS_PER_NODE --master_port=$MASTER_PORT \
    --master_addr $MASTER_ADDR --node_rank=$CURRENT_RANK \
    -m llava.train.train_mem \
    --longvila_sampler True \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path $MODEL_PATH \
    --version llama_3 \
    --seed 10 \
    --data_mixture realnav \
    --vision_tower google/siglip-so400m-patch14-384 \
    --mm_vision_select_feature cls_patch \
    --mm_projector mlp_downsample \
    --num_video_frames 8 \
    --tune_vision_tower $TUNE_VISION_TOWER \
    --tune_mm_projector $TUNE_MM_PROJECTOR \
    --tune_language_model $TUNE_LANGUAGE_MODEL \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio resize \
    --bf16 True \
    --output_dir $OUTPUT \
    --num_train_epochs $NUM_TRAIN_EPOCHS \
    --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH_SIZE \
    --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
    --do_eval False \
    --save_strategy "$SAVE_STRATEGY" \
    --fps 0.0 \
    --save_total_limit $SAVE_TOTAL_LIMIT \
    --save_only_model "$SAVE_ONLY_MODEL" \
    --learning_rate "$LEARNING_RATE" \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length $MODEL_MAX_LENGTH \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --lazy_preprocess True \
    --report_to "$REPORT_TO"
TRAIN_STATUS=$?
set -e

cleanup_best_monitor
BEST_MONITOR_PID=""
if [[ "$BEST_CHECKPOINT_MONITOR" == "1" ]]; then
    python scripts/monitor_best_checkpoints.py \
        --ckpt-dir "$OUTPUT" \
        --train-log "$LOG_FILE" \
        --keep "$BEST_CHECKPOINT_KEEP" \
        --save-steps "$STEPS_PER_EPOCH" \
        --score-mode "$BEST_CHECKPOINT_SCORE_MODE" \
        --once \
        --set-final-model-to-best \
        --monitor-log "$BEST_MONITOR_LOG" \
        --state-path "$BEST_MONITOR_STATE"
fi
trap - EXIT
exit "$TRAIN_STATUS"

# First generate annotations separately:
# bash scripts/convert_realnav_to_navila_vlnce_dog.sh
# Then train with the same command as before; this script will detach automatically:
# CUDA_VISIBLE_DEVICES=3 FULL_FINETUNE=1 n_node=1 GPUS_PER_NODE=1 MASTER_PORT=29551 MASTER_ADDR=127.0.0.1 CURRENT_RANK=0 bash scripts/train/sft_8frames_realnav_dog.sh
# CUDA_VISIBLE_DEVICES=1,3,2 FULL_FINETUNE=1 n_node=1 GPUS_PER_NODE=3 MASTER_PORT=29551 MASTER_ADDR=127.0.0.1 CURRENT_RANK=0 bash scripts/train/sft_8frames_realnav_dog.sh
# PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0,1,3,7 GPUS_PER_NODE=4 FULL_FINETUNE=1 bash scripts/train/sft_8frames_realnav_dog.sh
# Disable auto-background only when needed:
# RUN_IN_BACKGROUND=0 bash scripts/train/sft_8frames_realnav_dog.sh
