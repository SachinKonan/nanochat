#!/bin/bash
# setup_env.sh — Run ONCE on a viz/login node (GPU + internet).
# Creates a virtualenv under scratch, installs all deps via uv,
# pre-caches FA3 kernel for offline compute nodes.
# Does NOT set HF_HOME — uses the global value from ~/.bashrc.
set -e

PROJ=/scratch/gpfs/ZHUANGL/sk7524/nanochat
cd "$PROJ"

echo "=== nanochat environment setup ==="
echo "Project directory: $PROJ"
echo ""

# 1) Load CUDA toolkit
module load cudatoolkit/12.8
echo "CUDA toolkit loaded: $(nvcc --version | tail -1)"

# 2) Create venv under scratch (NOT $HOME)
if [ ! -d "$PROJ/.venv" ]; then
    echo "Creating virtualenv at $PROJ/.venv ..."
    uv venv "$PROJ/.venv" --python 3.11
else
    echo "Virtualenv already exists at $PROJ/.venv"
fi
source "$PROJ/.venv/bin/activate"

# 3) Set env vars so caches land under scratch
export WANDB_DIR="$PROJ"
export NANOCHAT_BASE_DIR="$PROJ"
export KERNELS_CACHE="$PROJ/.cache/kernels"
mkdir -p "$KERNELS_CACHE"

# 4) Install project deps via uv (never pip — venv pip resolves to system Python 3.9)
echo ""
echo "Installing project dependencies via uv..."
uv pip install -e ".[gpu]"

# 5) Pre-cache FA3 kernel so compute nodes don't need internet
echo ""
echo "Pre-caching FA3 kernel..."
python3 -c "
from kernels import get_kernel
print('Downloading flash-attention-3 kernel...')
get_kernel('varunneal/flash-attention-3')
print('FA3 kernel cached successfully.')
"

# 6) Compatibility report
echo ""
echo "=== Compatibility Report ==="
echo "Python:    $(python3 --version 2>&1)"
echo "PyTorch:   $(python3 -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'NOT INSTALLED')"
echo "CUDA:      $(python3 -c 'import torch; print(torch.version.cuda)' 2>/dev/null || echo 'N/A')"
echo "Liger:     $(python3 -c 'from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction; print("available (FLCE)")' 2>/dev/null || echo 'NOT available')"
echo "SonicMoE:  $(python3 -c 'import sonicmoe; print("available")' 2>/dev/null || echo 'NOT available (TorchMoE fallback)')"
echo "HF_HOME:   ${HF_HOME:-(not set, using default)}"
echo "WANDB_DIR: $WANDB_DIR"
echo ""
echo "=== Setup complete ==="
echo "To activate: source $PROJ/.venv/bin/activate"
