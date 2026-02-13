#!/bin/bash
# pipeline.sh — Launch full Task 1 + Task 2 experiment matrix
# Submits pretrain -> SFT chains with SLURM dependencies
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PRETRAIN="$SCRIPT_DIR/pretrain.sbatch"
SFT="$SCRIPT_DIR/sft.sbatch"

echo "=== Launching experiment pipeline ==="
echo ""

# ====== Task 1: Dense Baseline ======
DENSE_PT=$(sbatch --parsable --export=ALL,\
DEPTH=12,\
RUN_NAME=dense-baseline,\
USE_MOE=false,\
MODEL_TAG=dense \
    "$PRETRAIN")
echo "[Task1] dense pretrain: $DENSE_PT"

DENSE_SFT=$(sbatch --parsable --dependency=afterok:${DENSE_PT} --export=ALL,\
RUN_NAME=dense-sft,\
MODEL_TAG=dense \
    "$SFT")
echo "[Task1] dense sft (dep $DENSE_PT): $DENSE_SFT"

# ====== Task 1: MoE Aux Loss Sweep ======
for AUX in 0.001 0.01 0.1; do
    AUX_TAG=$(echo $AUX | tr '.' 'p')
    MOE_PT=$(sbatch --parsable --export=ALL,\
DEPTH=12,\
RUN_NAME="moe-aux${AUX_TAG}",\
USE_MOE=true,\
MOE_NUM_EXPERTS=64,\
MOE_TOP_K=8,\
MOE_INTERMEDIATE=256,\
AUX_LOSS_COEFF=${AUX},\
MODEL_TAG="moe-aux${AUX_TAG}" \
        "$PRETRAIN")
    echo "[Task1] moe-aux${AUX_TAG} pretrain: $MOE_PT"

    MOE_SFT=$(sbatch --parsable --dependency=afterok:${MOE_PT} --export=ALL,\
RUN_NAME="moe-sft-aux${AUX_TAG}",\
MODEL_TAG="moe-aux${AUX_TAG}" \
        "$SFT")
    echo "[Task1] moe-aux${AUX_TAG} sft (dep $MOE_PT): $MOE_SFT"
done

# ====== Task 2: Looped-MoE (uses best aux coeff — set BEST_AUX before running) ======
BEST_AUX=${BEST_AUX:-0.01}
echo ""
echo "[Task2] Using BEST_AUX=$BEST_AUX"

for STEPS in 2 4 8; do
    LOOP_PT=$(sbatch --parsable --export=ALL,\
DEPTH=12,\
RUN_NAME="loop-fixed-${STEPS}",\
USE_MOE=true,\
MOE_NUM_EXPERTS=64,\
MOE_TOP_K=8,\
MOE_INTERMEDIATE=256,\
AUX_LOSS_COEFF=${BEST_AUX},\
MAX_RECURRENCE=${STEPS},\
USE_ACT=false,\
MODEL_TAG="loop-fixed-${STEPS}" \
        "$PRETRAIN")
    echo "[Task2] loop-fixed-${STEPS} pretrain: $LOOP_PT"

    LOOP_SFT=$(sbatch --parsable --dependency=afterok:${LOOP_PT} --export=ALL,\
RUN_NAME="loop-fixed-${STEPS}-sft",\
MODEL_TAG="loop-fixed-${STEPS}" \
        "$SFT")
    echo "[Task2] loop-fixed-${STEPS} sft (dep $LOOP_PT): $LOOP_SFT"
done

# ACT run (max 8 steps)
ACT_PT=$(sbatch --parsable --export=ALL,\
DEPTH=12,\
RUN_NAME="loop-act-8",\
USE_MOE=true,\
MOE_NUM_EXPERTS=64,\
MOE_TOP_K=8,\
MOE_INTERMEDIATE=256,\
AUX_LOSS_COEFF=${BEST_AUX},\
MAX_RECURRENCE=8,\
USE_ACT=true,\
MODEL_TAG="loop-act-8" \
    "$PRETRAIN")
echo "[Task2] act-8 pretrain: $ACT_PT"

ACT_SFT=$(sbatch --parsable --dependency=afterok:${ACT_PT} --export=ALL,\
RUN_NAME="loop-act-8-sft",\
MODEL_TAG="loop-act-8" \
    "$SFT")
echo "[Task2] act-8 sft (dep $ACT_PT): $ACT_SFT"

# SFT-only ACT (pretrain base MoE, add ACT at SFT time)
BEST_AUX_TAG=$(echo ${BEST_AUX} | tr '.' 'p')
SFT_ONLY_ACT=$(sbatch --parsable --dependency=afterok:${MOE_PT} --export=ALL,\
RUN_NAME="sft-only-act-8",\
MODEL_TAG="moe-aux${BEST_AUX_TAG}",\
MAX_RECURRENCE=8,\
USE_ACT=true,\
AUX_LOSS_COEFF=${BEST_AUX} \
    "$SFT")
echo "[Task2] sft-only-act-8 (dep on last moe pretrain): $SFT_ONLY_ACT"

echo ""
echo "=== All jobs submitted ==="
echo "Monitor: watch squeue -u \$USER"
echo "Logs in: logs/"
