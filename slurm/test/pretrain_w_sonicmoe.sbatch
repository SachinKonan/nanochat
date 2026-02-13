#!/bin/bash
#SBATCH --job-name=test-sonicmoe
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200"
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test/moe/pretrain/sonicmoe/%j.out
#SBATCH --error=logs/test/moe/pretrain/sonicmoe/%j.err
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
export WANDB_MODE=disabled

python3 -m scripts.base_train \
    --depth=12 \
    --run="test-h200-moe-pretrain" \
    --model-tag="test-h200-moe" \
    --device-batch-size=8 \
    --total-batch-size=16384 \
    --num-iterations=50 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --moe-backend=sonic

echo "=== test_pretrain_w_moe_h200 PASSED ==="
