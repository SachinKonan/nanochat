#!/bin/bash
#SBATCH --job-name=nanochat-sft
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --gres=gpu:8
#SBATCH --partition=pli
#SBATCH --account=llm_explore
#SBATCH --output=logs/sft_%j.out
#SBATCH --error=logs/sft_%j.err
set -e

PROJ=/scratch/gpfs/ZHUANGL/sk7524/nanochat
cd $PROJ
source $PROJ/.venv/bin/activate
export NANOCHAT_BASE_DIR=$PROJ
export HF_HOME=$PROJ/.cache/huggingface
export WANDB_DIR=$PROJ
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Arguments (override via sbatch --export)
RUN_NAME=${RUN_NAME:-"sft"}
MODEL_TAG=${MODEL_TAG:-"d12"}
MAX_RECURRENCE=${MAX_RECURRENCE:-""}
USE_ACT=${USE_ACT:-""}
AUX_LOSS_COEFF=${AUX_LOSS_COEFF:-""}
ACT_LOSS_COEFF=${ACT_LOSS_COEFF:-""}

# Build override flags (only if explicitly set)
OVERRIDE_FLAGS=""
if [ -n "$MAX_RECURRENCE" ]; then
    OVERRIDE_FLAGS="$OVERRIDE_FLAGS --max-recurrence-steps=${MAX_RECURRENCE}"
fi
if [ "$USE_ACT" = "true" ]; then
    OVERRIDE_FLAGS="$OVERRIDE_FLAGS --use-act"
fi
if [ -n "$AUX_LOSS_COEFF" ]; then
    OVERRIDE_FLAGS="$OVERRIDE_FLAGS --aux-loss-coeff=${AUX_LOSS_COEFF}"
fi
if [ -n "$ACT_LOSS_COEFF" ]; then
    OVERRIDE_FLAGS="$OVERRIDE_FLAGS --act-loss-coeff=${ACT_LOSS_COEFF}"
fi

echo "=== SFT Config ==="
echo "RUN=$RUN_NAME  TAG=$MODEL_TAG"
echo "OVERRIDE_FLAGS=$OVERRIDE_FLAGS"
echo "==================="

torchrun --standalone --nproc_per_node=8 \
    -m scripts.chat_sft -- \
    --run="${RUN_NAME}" \
    --model-tag="${MODEL_TAG}" \
    ${OVERRIDE_FLAGS}

echo "SFT job ${RUN_NAME} completed at $(date)"
