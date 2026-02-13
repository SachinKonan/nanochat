#!/bin/bash
# dependencies.sh — Smoke test the full pretrain -> SFT pipeline
# Tests 3 paths: dense, MoE, MoE+loop. Each pretrain -> SFT with SLURM dependency.
set -e

echo "=== Launching test dependency chain ==="
echo "Partition: gpu-test | GPUs: 4 | Max steps: 50 | d=12"
echo ""

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ=/scratch/gpfs/ZHUANGL/sk7524/nanochat

# Create log directories (SLURM won't create them)
mkdir -p "$PROJ/logs/test/mlp/pretrain/base"
mkdir -p "$PROJ/logs/test/mlp/sft/base"
mkdir -p "$PROJ/logs/test/moe/pretrain/base"
mkdir -p "$PROJ/logs/test/moe/pretrain/w_loop"
mkdir -p "$PROJ/logs/test/moe/sft/base"
mkdir -p "$PROJ/logs/test/moe/sft/w_loop"

# ---------- Path 1: Dense ----------
DENSE_PT=$(sbatch --parsable "$SCRIPT_DIR/pretrain.sbatch")
echo "[dense] pretrain submitted: $DENSE_PT"

DENSE_SFT=$(sbatch --parsable --dependency=afterok:${DENSE_PT} "$SCRIPT_DIR/sft.sbatch")
echo "[dense] sft submitted (depends on $DENSE_PT): $DENSE_SFT"

# ---------- Path 2: MoE (no loop) ----------
MOE_PT=$(sbatch --parsable "$SCRIPT_DIR/pretrain_w_moe.sbatch")
echo "[moe] pretrain submitted: $MOE_PT"

MOE_SFT=$(sbatch --parsable --dependency=afterok:${MOE_PT} "$SCRIPT_DIR/sft_w_moe.sbatch")
echo "[moe] sft submitted (depends on $MOE_PT): $MOE_SFT"

# ---------- Path 3: MoE + loop ----------
LOOP_PT=$(sbatch --parsable "$SCRIPT_DIR/pretrain_w_moe_w_loop.sbatch")
echo "[moe+loop] pretrain submitted: $LOOP_PT"

LOOP_SFT=$(sbatch --parsable --dependency=afterok:${LOOP_PT} "$SCRIPT_DIR/sft_w_moe_w_loop.sbatch")
echo "[moe+loop] sft submitted (depends on $LOOP_PT): $LOOP_SFT"

echo ""
echo "=== All test jobs submitted ==="
echo "Monitor: watch squeue -u \$USER"
echo ""
echo "Expected chain:"
echo "  dense:    $DENSE_PT -> $DENSE_SFT"
echo "  moe:      $MOE_PT -> $MOE_SFT"
echo "  moe+loop: $LOOP_PT -> $LOOP_SFT"
echo ""
echo "If all 6 jobs complete without error, the pipeline is functional."
echo "Check logs/test_*.out for '=== ... PASSED ===' markers."
