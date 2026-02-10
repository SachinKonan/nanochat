#!/bin/bash
#SBATCH --job-name=test-pretrain-moe-loop
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_pretrain_moe_loop_%j.out
#SBATCH --error=logs/test_pretrain_moe_loop_%j.err

# Smoke test: Looped-MoE pretrain at d=12 on 4 GPUs, ~50 steps
# Fixed recurrence=4, plus an ACT run with max_steps=4.
# Runs both variants sequentially to test both code paths.

set -e
cd /home/user/nanochat
source .venv/bin/activate
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
mkdir -p logs

echo "=== Fixed recurrence (4 steps) ==="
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
    --model-tag=test-moe-loop-fixed4 \
    --run=dummy \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4

echo ""
echo "=== ACT recurrence (max 4 steps) ==="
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
    --model-tag=test-moe-loop-act4 \
    --run=dummy \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4 \
    --use-act \
    --act-loss-coeff=0.01

echo "Looped-MoE pretrain smoke test completed at $(date)"
