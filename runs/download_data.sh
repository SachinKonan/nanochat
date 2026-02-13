#!/bin/bash
# download_data.sh — Run ONCE on the login node (has internet).
# Pre-downloads all datasets, trains the tokenizer, and caches eval bundles.
# Does NOT override HF_HOME — uses the global value from ~/.bashrc.
set -e

PROJ=/scratch/gpfs/ZHUANGL/sk7524/nanochat
cd "$PROJ"
source "$PROJ/.venv/bin/activate"

export NANOCHAT_BASE_DIR="$PROJ"

echo "=== Downloading data for offline training ==="
echo "HF_HOME: ${HF_HOME:-(not set, using default)}"
echo ""

# 1) FineWeb-Edu dataset shards (pretraining data)
echo "--- Downloading FineWeb-Edu dataset shards ---"
python3 -m nanochat.dataset
echo "  FineWeb-Edu: done"

# 2) Train the tokenizer (skip if already exists)
echo ""
echo "--- Training tokenizer ---"
TOKENIZER_DIR="$PROJ/tokenizer"
if [ -f "$TOKENIZER_DIR/tokenizer.pkl" ]; then
    echo "  Tokenizer already exists at $TOKENIZER_DIR, skipping."
else
    python3 -m scripts.tok_train
    echo "  Tokenizer training: done"
fi

# 3) Verify tokenizer
echo ""
echo "--- Verifying tokenizer ---"
python3 -c "
from nanochat.tokenizer import get_tokenizer
tok = get_tokenizer()
print(f'  Tokenizer loaded: vocab_size={tok.get_vocab_size()}')
"

# 4) Pre-download SFT datasets via HuggingFace datasets
echo ""
echo "--- Downloading SFT datasets ---"
python3 -c "
from datasets import load_dataset
# SmolTalk
print('  Downloading SmolTalk...')
load_dataset('HuggingFaceTB/smoltalk', 'all')
# MMLU
print('  Downloading MMLU...')
load_dataset('cais/mmlu', 'all')
# GSM8K
print('  Downloading GSM8K...')
load_dataset('openai/gsm8k', 'main')
# ARC
print('  Downloading ARC...')
load_dataset('allenai/ai2_arc', 'ARC-Easy')
load_dataset('allenai/ai2_arc', 'ARC-Challenge')
print('  All SFT datasets downloaded.')
"

# 5) Download eval_bundle.zip for CORE metric
echo ""
echo "--- Downloading eval_bundle.zip ---"
EVAL_BUNDLE_URL="https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
if [ -d "$PROJ/eval_bundle" ]; then
    echo "  eval_bundle already exists, skipping."
elif [ -f "$PROJ/eval_bundle.zip" ]; then
    echo "  eval_bundle.zip found, extracting..."
    unzip -q "$PROJ/eval_bundle.zip" -d "$PROJ"
    echo "  eval_bundle extracted."
else
    echo "  Downloading eval_bundle.zip..."
    wget -q "$EVAL_BUNDLE_URL" -O "$PROJ/eval_bundle.zip"
    unzip -q "$PROJ/eval_bundle.zip" -d "$PROJ"
    echo "  eval_bundle downloaded and extracted."
fi

echo ""
echo "=== All data downloaded successfully ==="
echo "Compute nodes can now run in offline mode."
echo "Set these env vars in SLURM scripts:"
echo "  export TRANSFORMERS_OFFLINE=1"
echo "  export HF_DATASETS_OFFLINE=1"
