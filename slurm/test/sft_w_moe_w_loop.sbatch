#!/bin/bash
#SBATCH --job-name=test-sft-loop
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --constraint="gpu80"
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test/moe/sft/w_loop/%j.out
#SBATCH --error=logs/test/moe/sft/w_loop/%j.err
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

# Test fixed recurrence SFT (loads from test-loop-fixed4 pretrained checkpoint)
torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --run="test-loop-fixed4-sft" \
    --model-tag="test-loop-fixed4" \
    --device-batch-size=4 \
    --num-iterations=50 \
    --dry-run

echo "--- Fixed recurrence SFT OK ---"

# Test ACT SFT (loads from test-loop-act4 pretrained checkpoint)
torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --run="test-loop-act4-sft" \
    --model-tag="test-loop-act4" \
    --device-batch-size=4 \
    --num-iterations=50 \
    --dry-run

echo "=== test_sft_w_moe_w_loop PASSED ==="
