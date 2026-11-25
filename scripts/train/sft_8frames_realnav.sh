#!/bin/bash

# Usage:
#   CUDA_VISIBLE_DEVICES=0,4,7 GPUS_PER_NODE=3 MASTER_PORT=29551 MASTER_ADDR=127.0.0.1 \
#       bash scripts/train/sft_8frames_realnav.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

OUTPUT=${OUTPUT:-train_out/checkpoints/navila-8b-realnav-sft}
MODEL_PATH=${MODEL_PATH:-checkpoints/navila_base}
REALNAV_DATA_ROOT=${REALNAV_DATA_ROOT:-dataset/NaVILA-RealNav}
LOG_ROOT=${LOG_ROOT:-logs}
RUN_IN_BACKGROUND=${RUN_IN_BACKGROUND:-1}
FULL_FINETUNE=${FULL_FINETUNE:-1}
n_node=${n_node:-1}
CURRENT_RANK=${CURRENT_RANK:-0}

export WANDB_BASE_URL="https://api.wandb.ai"
export WANDB_PROJECT="navila_realv1.0"

REPORT_TO=${REPORT_TO:-none}

if [[ "$RUN_IN_BACKGROUND" == "1" && -z "${NAVILA_BG_LAUNCHED:-}" ]]; then
    mkdir -p "$LOG_ROOT"
    LOG_FILE=${LOG_FILE:-$LOG_ROOT/realnav_train_$(date +%Y%m%d_%H%M%S).log}
    echo "[NaVILA] Launching background training"
    echo "[NaVILA] Log file: $LOG_FILE"
    nohup env \
        NAVILA_BG_LAUNCHED=1 \
        OUTPUT="$OUTPUT" \
        MODEL_PATH="$MODEL_PATH" \
        REALNAV_DATA_ROOT="$REALNAV_DATA_ROOT" \
        LOG_ROOT="$LOG_ROOT" \
        RUN_IN_BACKGROUND=1 \
        FULL_FINETUNE="$FULL_FINETUNE" \
        n_node="$n_node" \
        GPUS_PER_NODE="${GPUS_PER_NODE:-1}" \
        MASTER_PORT="${MASTER_PORT:-29501}" \
        MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" \
        CURRENT_RANK="$CURRENT_RANK" \
        PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}" \
        GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-16}" \
        MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-2048}" \
        NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-100}" \
        SAVE_STEPS="${SAVE_STEPS:-200}" \
        SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-30}" \
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
        WANDB_BASE_URL="$WANDB_BASE_URL" \
        WANDB_PROJECT="$WANDB_PROJECT" \
        bash "$0" > "$LOG_FILE" 2>&1 < /dev/null &
    echo "[NaVILA] Background PID: $!"
    exit 0
fi

# Safe defaults for single-node training.
GPUS_PER_NODE=${GPUS_PER_NODE:-1}
MASTER_PORT=${MASTER_PORT:-29501}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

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

PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-16}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048}
NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-100}
SAVE_STEPS=${SAVE_STEPS:-200}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-30}

# Ensure repo root is discoverable for python imports when launched by torchrun.
export PYTHONPATH="$(pwd):${PYTHONPATH}"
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
echo "[NaVILA] GRADIENT_ACCUMULATION_STEPS=$GRADIENT_ACCUMULATION_STEPS"
echo "[NaVILA] MODEL_MAX_LENGTH=$MODEL_MAX_LENGTH"
echo "[NaVILA] NUM_TRAIN_EPOCHS=$NUM_TRAIN_EPOCHS"
echo "[NaVILA] SAVE_STEPS=$SAVE_STEPS"
echo "[NaVILA] SAVE_TOTAL_LIMIT=$SAVE_TOTAL_LIMIT"
echo "[NaVILA] WANDB_PROJECT=$WANDB_PROJECT"
echo "[NaVILA] PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
echo "[NaVILA] ==================================="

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
    --save_strategy "steps" \
    --save_steps $SAVE_STEPS \
    --fps 0.0 \
    --save_total_limit $SAVE_TOTAL_LIMIT \
    --learning_rate 1e-4 \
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

# First generate annotations separately:
# bash scripts/convert_realnav_to_navila_vlnce.sh
# Then train with the same command as before; this script will detach automatically:
# CUDA_VISIBLE_DEVICES=3 FULL_FINETUNE=1 n_node=1 GPUS_PER_NODE=1 MASTER_PORT=29551 MASTER_ADDR=127.0.0.1 CURRENT_RANK=0 bash scripts/train/sft_8frames_realnav.sh
# CUDA_VISIBLE_DEVICES=1,3,2 FULL_FINETUNE=1 n_node=1 GPUS_PER_NODE=3 MASTER_PORT=29551 MASTER_ADDR=127.0.0.1 CURRENT_RANK=0 bash scripts/train/sft_8frames_realnav.sh
# CUDA_VISIBLE_DEVICES=0,4,7 GPUS_PER_NODE=3 MASTER_PORT=29551 MASTER_ADDR=127.0.0.1 bash scripts/train/sft_8frames_realnav.sh
# Disable auto-background only when needed:
# RUN_IN_BACKGROUND=0 bash scripts/train/sft_8frames_realnav.sh
