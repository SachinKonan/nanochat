#!/bin/bash
#SBATCH --job-name=test-sft-moe
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_sft_moe_%j.out
#SBATCH --error=logs/test_sft_moe_%j.err

# Smoke test: MoE SFT at d=12 on 4 GPUs, ~50 steps
# Requires a pretrained MoE checkpoint at test-moe (run test_pretrain_w_moe.sbatch first
# with --save-every=50 or modify to save at end).

set -e
cd /home/user/nanochat
source .venv/bin/activate
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
mkdir -p logs

torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --model-tag=test-moe \
    --num-iterations=50 \
    --device-batch-size=16 \
    --total-batch-size=262144 \
    --eval-every=25 \
    --run=dummy \
    --dry-run

echo "MoE SFT smoke test completed at $(date)"
