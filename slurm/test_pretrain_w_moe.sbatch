#!/bin/bash
#SBATCH --job-name=test-pretrain-moe
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_pretrain_moe_%j.out
#SBATCH --error=logs/test_pretrain_moe_%j.err

# Smoke test: MoE pretrain at d=12 on 4 GPUs, ~50 steps
# 64 experts, top-8, SwiGLU, aux_loss_coeff=0.01, no recurrence.

set -e
cd /home/user/nanochat
source .venv/bin/activate
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
mkdir -p logs

torchrun --standalone --nproc_per_node=4 \
    -m scripts.base_train -- \
    --depth=12 \
    --num-iterations=50 \
    --device-batch-size=16 \
    --total-batch-size=262144 \
    --eval-every=25 \
    --core-metric-every=-1 \
    --sample-every=-1 \
    --save-every=-1 \
    --model-tag=test-moe \
    --run=dummy \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01

echo "MoE pretrain smoke test completed at $(date)"
