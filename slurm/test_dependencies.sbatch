#!/bin/bash
#SBATCH --job-name=test-dependencies
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_dependencies_%j.out
#SBATCH --error=logs/test_dependencies_%j.err

# End-to-end pipeline smoke test: pretrain → checkpoint → SFT → eval
# Tests that checkpoints save/load correctly across stages for all 3 variants:
#   1. Dense
#   2. MoE (no recurrence)
#   3. Looped-MoE (fixed recurrence=4)
#
# Each variant does: pretrain 30 steps → save → SFT 30 steps (loads checkpoint) → eval
# If any stage fails, the script aborts (set -e).

set -e
cd /home/user/nanochat
source .venv/bin/activate
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
mkdir -p logs

NPROC=4
DEPTH=12
ITERS=30
DBS=16
TBS=262144

echo "============================================================"
echo "=== Stage 1/9: Dense pretrain (${ITERS} steps) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.base_train -- \
    --depth=$DEPTH \
    --num-iterations=$ITERS \
    --device-batch-size=$DBS \
    --total-batch-size=$TBS \
    --eval-every=-1 \
    --core-metric-every=-1 \
    --sample-every=-1 \
    --save-every=$ITERS \
    --model-tag=deptest-dense \
    --run=dummy
echo ">>> Dense pretrain checkpoint saved."

echo ""
echo "============================================================"
echo "=== Stage 2/9: Dense SFT (${ITERS} steps, loads checkpoint) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.chat_sft -- \
    --model-tag=deptest-dense \
    --num-iterations=$ITERS \
    --device-batch-size=$DBS \
    --total-batch-size=$TBS \
    --eval-every=-1 \
    --run=dummy \
    --dry-run
echo ">>> Dense SFT completed (checkpoint loaded successfully)."

echo ""
echo "============================================================"
echo "=== Stage 3/9: Dense eval (loads pretrained checkpoint) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.base_eval -- \
    --model-tag=deptest-dense \
    --device-batch-size=$DBS
echo ">>> Dense eval completed."

echo ""
echo "============================================================"
echo "=== Stage 4/9: MoE pretrain (${ITERS} steps) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.base_train -- \
    --depth=$DEPTH \
    --num-iterations=$ITERS \
    --device-batch-size=$DBS \
    --total-batch-size=$TBS \
    --eval-every=-1 \
    --core-metric-every=-1 \
    --sample-every=-1 \
    --save-every=$ITERS \
    --model-tag=deptest-moe \
    --run=dummy \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01
echo ">>> MoE pretrain checkpoint saved."

echo ""
echo "============================================================"
echo "=== Stage 5/9: MoE SFT (${ITERS} steps, loads checkpoint) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.chat_sft -- \
    --model-tag=deptest-moe \
    --num-iterations=$ITERS \
    --device-batch-size=$DBS \
    --total-batch-size=$TBS \
    --eval-every=-1 \
    --run=dummy \
    --dry-run
echo ">>> MoE SFT completed (checkpoint loaded successfully)."

echo ""
echo "============================================================"
echo "=== Stage 6/9: MoE eval (loads pretrained checkpoint) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.base_eval -- \
    --model-tag=deptest-moe \
    --device-batch-size=$DBS
echo ">>> MoE eval completed."

echo ""
echo "============================================================"
echo "=== Stage 7/9: Looped-MoE pretrain (${ITERS} steps, fixed recurrence=4) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.base_train -- \
    --depth=$DEPTH \
    --num-iterations=$ITERS \
    --device-batch-size=$DBS \
    --total-batch-size=$TBS \
    --eval-every=-1 \
    --core-metric-every=-1 \
    --sample-every=-1 \
    --save-every=$ITERS \
    --model-tag=deptest-moe-loop \
    --run=dummy \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4
echo ">>> Looped-MoE pretrain checkpoint saved."

echo ""
echo "============================================================"
echo "=== Stage 8/9: Looped-MoE SFT (${ITERS} steps, loads checkpoint) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.chat_sft -- \
    --model-tag=deptest-moe-loop \
    --num-iterations=$ITERS \
    --device-batch-size=$DBS \
    --total-batch-size=$TBS \
    --eval-every=-1 \
    --run=dummy \
    --dry-run
echo ">>> Looped-MoE SFT completed (checkpoint loaded successfully)."

echo ""
echo "============================================================"
echo "=== Stage 9/9: Looped-MoE eval (loads pretrained checkpoint) ==="
echo "============================================================"
torchrun --standalone --nproc_per_node=$NPROC \
    -m scripts.base_eval -- \
    --model-tag=deptest-moe-loop \
    --device-batch-size=$DBS
echo ">>> Looped-MoE eval completed."

echo ""
echo "============================================================"
echo "=== ALL 9 STAGES PASSED ==="
echo "============================================================"
echo "Pipeline test completed successfully at $(date)"
echo "Tested: Dense, MoE, Looped-MoE — each through pretrain → SFT → eval"
