#!/bin/bash
#SBATCH --job-name=test-sft-moe-loop
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_sft_moe_loop_%j.out
#SBATCH --error=logs/test_sft_moe_loop_%j.err

# Smoke test: Looped-MoE SFT at d=12 on 4 GPUs, ~50 steps
# Requires a pretrained looped-MoE checkpoint at test-moe-loop-fixed4
# (run test_pretrain_w_moe_w_loop.sbatch first with --save-every=50).

set -e
cd /home/user/nanochat
source .venv/bin/activate
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
mkdir -p logs

torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --model-tag=test-moe-loop-fixed4 \
    --num-iterations=50 \
    --device-batch-size=16 \
    --total-batch-size=262144 \
    --eval-every=25 \
    --run=dummy \
    --dry-run

echo "Looped-MoE SFT smoke test completed at $(date)"
