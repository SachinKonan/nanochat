#!/bin/bash
#SBATCH --job-name=moe-sweep
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --gres=gpu:8
#SBATCH --partition=pli
#SBATCH --account=llm_explore
#SBATCH --array=0-2
#SBATCH --output=logs/sweep_%A_%a.out
#SBATCH --error=logs/sweep_%A_%a.err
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

DEPTH=${DEPTH:-12}
AUX_COEFFS=(0.001 0.01 0.1)
AUX=${AUX_COEFFS[$SLURM_ARRAY_TASK_ID]}
AUX_TAG=$(echo $AUX | tr '.' 'p')

echo "=== Sweep: aux_loss_coeff=$AUX (task $SLURM_ARRAY_TASK_ID) ==="

torchrun --standalone --nproc_per_node=8 \
    -m scripts.base_train -- \
    --depth=${DEPTH} \
    --run="moe-sweep-aux${AUX_TAG}" \
    --model-tag="moe-aux${AUX_TAG}" \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=0 \
    --aux-loss-coeff=${AUX}

echo "Sweep task $SLURM_ARRAY_TASK_ID (aux=$AUX) completed at $(date)"
