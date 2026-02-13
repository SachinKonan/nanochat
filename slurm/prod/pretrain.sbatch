#!/bin/bash
#SBATCH --job-name=nanochat-pretrain
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --gres=gpu:8
#SBATCH --partition=pli
#SBATCH --account=llm_explore
#SBATCH --output=logs/pretrain_%j.out
#SBATCH --error=logs/pretrain_%j.err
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
DEPTH=${DEPTH:-12}
RUN_NAME=${RUN_NAME:-"pretrain-d${DEPTH}"}
MODEL_TAG=${MODEL_TAG:-"d${DEPTH}"}
USE_MOE=${USE_MOE:-"false"}
MOE_NUM_EXPERTS=${MOE_NUM_EXPERTS:-64}
MOE_TOP_K=${MOE_TOP_K:-8}
MOE_INTERMEDIATE=${MOE_INTERMEDIATE:-0}
AUX_LOSS_COEFF=${AUX_LOSS_COEFF:-0.01}
MAX_RECURRENCE=${MAX_RECURRENCE:-1}
USE_ACT=${USE_ACT:-"false"}
ACT_LOSS_COEFF=${ACT_LOSS_COEFF:-0.01}
MOE_BACKEND=${MOE_BACKEND:-sonic}

# Build MoE flags
MOE_FLAGS=""
if [ "$USE_MOE" = "true" ]; then
    MOE_FLAGS="--use-moe \
        --moe-num-experts=${MOE_NUM_EXPERTS} \
        --moe-top-k=${MOE_TOP_K} \
        --moe-intermediate=${MOE_INTERMEDIATE} \
        --aux-loss-coeff=${AUX_LOSS_COEFF} \
        --max-recurrence-steps=${MAX_RECURRENCE} \
        --act-loss-coeff=${ACT_LOSS_COEFF} \
        --moe-backend=${MOE_BACKEND}"
    if [ "$USE_ACT" = "true" ]; then
        MOE_FLAGS="$MOE_FLAGS --use-act"
    fi
fi

echo "=== Pretrain Config ==="
echo "DEPTH=$DEPTH  RUN=$RUN_NAME  TAG=$MODEL_TAG"
echo "USE_MOE=$USE_MOE  EXPERTS=$MOE_NUM_EXPERTS  TOP_K=$MOE_TOP_K"
echo "MAX_RECURRENCE=$MAX_RECURRENCE  USE_ACT=$USE_ACT"
echo "========================"

torchrun --standalone --nproc_per_node=8 \
    -m scripts.base_train -- \
    --depth=${DEPTH} \
    --run="${RUN_NAME}" \
    --model-tag="${MODEL_TAG}" \
    ${MOE_FLAGS}

echo "Pretrain job ${RUN_NAME} completed at $(date)"
echo "Model tag: ${MODEL_TAG}"
