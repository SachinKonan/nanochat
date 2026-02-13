#!/bin/bash
#SBATCH --job-name=test-sft-moe
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --constraint="gpu80"
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test/moe/sft/base/%j.out
#SBATCH --error=logs/test/moe/sft/base/%j.err
set -e
module load proxy/default

PROJ=/scratch/gpfs/ZHUANGL/sk7524/nanochat
cd $PROJ
source $PROJ/.venv/bin/activate
export NANOCHAT_BASE_DIR=$PROJ
export WANDB_DIR=$PROJ
export KERNELS_CACHE=$PROJ/.cache/kernels
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --run="test-moe-sft" \
    --model-tag="test-moe" \
    --device-batch-size=8 \
    --num-iterations=50 \
    --dry-run

echo "=== test_sft_w_moe PASSED ==="
