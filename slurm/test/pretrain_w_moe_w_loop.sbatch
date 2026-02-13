#!/bin/bash
#SBATCH --job-name=test-pretrain-loop
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --constraint="gpu80"
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test/moe/pretrain/w_loop/%j.out
#SBATCH --error=logs/test/moe/pretrain/w_loop/%j.err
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

# Test fixed recurrence (N=4)
torchrun --standalone --nproc_per_node=4 \
    -m scripts.base_train -- \
    --depth=12 \
    --run="test-loop-fixed4" \
    --model-tag="test-loop-fixed4" \
    --device-batch-size=4 \
    --num-iterations=50 \
    --core-metric-every=-1 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4 \
    --moe-backend=torch

echo "--- Fixed recurrence OK ---"

# Test ACT (max_steps=4)
torchrun --standalone --nproc_per_node=4 \
    -m scripts.base_train -- \
    --depth=12 \
    --run="test-loop-act4" \
    --model-tag="test-loop-act4" \
    --device-batch-size=4 \
    --num-iterations=50 \
    --core-metric-every=-1 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4 \
    --use-act \
    --moe-backend=torch

echo "=== test_pretrain_w_moe_w_loop PASSED ==="
