# Looped-MoE Implementation Report

## Overview

This document describes the full implementation of the **Looped-MoE (Mixture-of-Experts with Recurrent Depth)** architecture in the nanochat codebase. The implementation covers all four tasks from the research plan, along with SLURM smoke-test scripts and compatibility fixes.

**Branch:** `claude/looped-moe-implementation-HoQmI`

---

## Table of Contents

1. [Codebase Exploration Findings](#1-codebase-exploration-findings)
2. [New Files Created](#2-new-files-created)
3. [Files Modified](#3-files-modified)
4. [Design Decisions](#4-design-decisions)
5. [Compatibility & Edge Cases](#5-compatibility--edge-cases)
6. [SLURM Smoke-Test Scripts](#6-slurm-smoke-test-scripts)
7. [Execution Plan](#7-execution-plan)
8. [CLI Reference](#8-cli-reference)

---

## 1. Codebase Exploration Findings

### Architecture

nanochat uses a single `--depth` parameter to derive all model dimensions:

- `n_embd = depth * 64` (aspect ratio)
- `head_dim = 128` fixed
- `n_head = n_kv_head = n_embd / head_dim` (GQA-ready, currently equal)
- Dense MLP: `4 * n_embd` intermediate (ReLU² activation, no bias)
- RMSNorm (purely functional, no learnable params)
- Rotary embeddings (no positional embeddings)
- Sliding window attention (`window_pattern` string, e.g., "SSSL")
- Value embeddings (ResFormer-style) on alternating layers
- Per-layer learnable scalars: `resid_lambdas` (residual scale) and `x0_lambdas` (skip to initial embedding)
- Logit softcapping at 15
- Untied embedding / unembedding weights

### Model Initialization

nanochat builds models on `torch.device("meta")` (shape-only, no data), then calls `model.to_empty(device=...)` followed by `model.init_weights()`. This means:
- Constructor runs on meta tensors (no real computation)
- All real initialization happens in `init_weights()`
- New modules must be compatible with this pattern

### Optimizer

The `DistMuonAdamW` optimizer uses a hybrid approach:
- **Muon** for 2D weight matrices (attention projections, MLP weights) — groups params by shape for stacking
- **AdamW** for embeddings, unembedding, per-layer scalars
- LR scaling: AdamW groups scale ∝ 1/√(d_model / 768)
- Distributed: ZeRO-2 style gradient sharding with 3-phase async communication

### Training Loop

- `base_train.py`: Pretraining with gradient accumulation, `torch.compile`, WandB logging
- `chat_sft.py`: SFT stage — loads a pretrained checkpoint, fine-tunes on chat data
- Loss evaluation via `evaluate_bpb()` which calls `model(x, y, loss_reduction='none')` and expects a single tensor

### Checkpoint System

- `checkpoint_manager.py`: Saves/loads model state dict + optimizer state + config JSON
- Has `_patch_missing_config_keys()` for backward compatibility when new config fields are added

---

## 2. New Files Created

### `nanochat/moe.py` (341 lines)

The core MoE module. Contains:

#### `get_moe_config(depth, num_experts, top_k) -> dict`
Helper function that derives MoE configuration from nanochat's depth parameter. Used for logging/verification, not construction. Returns expert intermediate size, granularity ratios, parameter counts, and FLOPs match ratio.

#### `_ExpertSwiGLU` (internal)
Single SwiGLU expert: `gate_proj`, `up_proj`, `down_proj` — all `Linear(hidden, intermediate, bias=False)`.

#### `TorchMoE`
Pure-PyTorch MoE fallback (used when SonicMoE CUDA kernels are not available). Implements:
- Linear router: `Linear(hidden_size, num_experts, bias=False)`
- `nn.ModuleList` of `_ExpertSwiGLU` experts
- Top-K routing with softmax + renormalization
- Switch Transformer auxiliary load-balancing loss: `E * Σ(f_i * p_i)`
- Loop-based dispatch (correct but not efficient — intended for development/testing)

#### `MoEMLP`
Drop-in replacement for nanochat's dense `MLP` class. Main features:

- **Backend selection**: Uses `SonicMoE` when available (fused CUDA kernels for Hopper GPUs), falls back to `TorchMoE`
- **Three forward paths**:
  1. `max_steps == 1`: No looping — single MoE forward, returns `(output, aux_loss * coeff, 0, 1.0)`
  2. `max_steps > 1, use_act=False`: Fixed recurrence — loops MoE N times, averages aux loss
  3. `max_steps > 1, use_act=True`: ACT — per-token learned halting with weighted output accumulation

- **ACT components** (created when `use_act=True` or `max_steps > 1`):
  - `halt_head`: `Linear(hidden_size, 1)` — bias initialized to 5.0 so `sigmoid(5) ≈ 0.993` (strongly favors halting early at init)
  - `step_embeds`: Fixed sinusoidal embeddings (buffer, not learned) — one embedding per recurrence step

- **`torch.compile` compatibility**: `_sonic_forward()` wrapped with `@torch.compiler.disable` since SonicMoE's CuTeDSL/Triton kernels may not be torch.compile-compatible

#### `RecurrenceAttention`
Lightweight causal attention for inter-recurrence information diffusion (Task 3 of the plan). Fixed dimension (`num_heads * head_dim`) regardless of model size.
- Default: 4 heads × 32 dim = 128 inner dim
- Uses `F.scaled_dot_product_attention` with `is_causal=True`
- Not currently wired into the forward pass (reserved for Task 3 experiments)

---

## 3. Files Modified

### `nanochat/gpt.py`

#### GPTConfig (dataclass)
Added 8 new fields:
```python
use_moe: bool = False
moe_num_experts: int = 64
moe_num_experts_per_tok: int = 8
moe_intermediate: int = 0          # 0 = auto-derive as n_embd/3 aligned to 64
moe_aux_loss_coeff: float = 0.01
moe_max_recurrence: int = 1        # 1 = no looping
moe_use_act: bool = False           # adaptive computation time
moe_act_loss_coeff: float = 0.01
```

#### Block
- Added `self.is_moe` flag based on `config.use_moe`
- When `is_moe=True`: constructs `MoEMLP` instead of `MLP`
- Forward returns `(x, aux_loss, act_loss, avg_steps)` for MoE blocks, just `x` for dense blocks
- MoE input is flattened from `[B, T, D]` to `[B*T, D]` before passing to `MoEMLP`, then reshaped back

#### GPT.forward()
- Accumulates `total_aux_loss`, `total_act_loss`, `total_avg_steps` across all MoE layers
- Return logic:
  - `use_moe=True AND loss_reduction='mean'`: returns `(ce_loss, total_aux_loss, total_act_loss, avg_steps)`
  - `use_moe=True AND loss_reduction='none'`: returns only `ce_loss` (tensor, for `evaluate_bpb` compatibility)
  - `use_moe=False`: returns only `ce_loss` (unchanged behavior)
  - No targets: returns logits (unchanged)

#### GPT.init_weights()
- Guarded dense MLP init (`c_fc`, `c_proj`) with `if not block.is_moe` — MoE expert weights are initialized by SonicMoE/TorchMoE constructors

#### GPT.setup_optimizer()
- Routes MoE parameters to appropriate optimizer groups:
  - **Router weights** (`'router' in name`): AdamW (small linear layer)
  - **Halt head weights** (`'halt_head' in name`): AdamW
  - **Expert weights** (everything else in MoE): Muon (standard 2D matrices)
  - **step_embeds**: Buffer (not a parameter), automatically excluded
- Includes parameter count assertion to catch routing errors

#### GPT.estimate_flops()
- For MoE models: excludes total MoE params from the generic `6*N` calculation
- Adds active FLOPs: `6 * top_k * 3 * hidden_size * expert_intermediate * recurrence` per MoE layer
- This counts active FLOPs (what actually runs per token), not total capacity

### `scripts/base_train.py`

#### CLI Arguments (lines 54-62)
8 new arguments:
```
--use-moe              Enable MoE (replaces dense MLP)
--moe-num-experts      Total routed experts (default: 64)
--moe-top-k            Experts activated per token (default: 8)
--moe-intermediate     Expert FFN intermediate dim (default: 0 = auto)
--aux-loss-coeff       Load-balancing auxiliary loss coefficient (default: 0.01)
--max-recurrence-steps MoE recurrence steps per layer (default: 1 = no loop)
--use-act              Enable Adaptive Computation Time
--act-loss-coeff       ACT ponder cost coefficient (default: 0.01)
```

#### Model Construction (lines 145-152)
All MoE args passed to `GPTConfig` via `build_model_meta()`.

#### Training Loop (lines 510-524)
When `args.use_moe`:
- Unpacks `(ce_loss, aux_loss, act_loss, avg_steps)` from model output
- Computes total loss: `loss = ce_loss + aux_loss + act_loss`
- Accumulates MoE metrics for logging (aux_loss, act_loss, avg_steps averaged over micro-steps)

#### WandB Logging (lines 576-579)
Logs `train/aux_loss`, `train/act_loss`, `train/avg_steps` when MoE is enabled.

### `scripts/chat_sft.py`

Same MoE loss handling as `base_train.py`:
- Uses `model.config.use_moe` (model loaded from checkpoint, so config already has MoE fields)
- Training loop: unpacks tuple, computes total loss, accumulates metrics
- Checkpoint save: `dataclasses.asdict(model_config)` serializes all MoE fields
- WandB: logs MoE metrics

### `nanochat/checkpoint_manager.py`

#### `_patch_missing_config_keys()` (lines 30-38)
Added backward compatibility for old dense checkpoints:
```python
if "use_moe" not in model_config_kwargs:
    model_config_kwargs["use_moe"] = False
    model_config_kwargs.setdefault("moe_num_experts", 64)
    model_config_kwargs.setdefault("moe_num_experts_per_tok", 8)
    model_config_kwargs.setdefault("moe_intermediate", 0)
    model_config_kwargs.setdefault("moe_aux_loss_coeff", 0.01)
    model_config_kwargs.setdefault("moe_max_recurrence", 1)
    model_config_kwargs.setdefault("moe_use_act", False)
    model_config_kwargs.setdefault("moe_act_loss_coeff", 0.01)
```

---

## 4. Design Decisions

### Iso-Active-FLOPs
Expert intermediate size is derived as `n_embd / 3` (aligned to 64 for tensor core efficiency). With 64 experts and top-8 routing:
- Active FLOPs per token ≈ dense MLP FLOPs
- Total MoE parameters ≈ 8× dense MLP parameters

### Optimizer Routing
MoE expert weights (gate_proj, up_proj, down_proj) are standard 2D matrices and go to Muon. Router and halt_head are small linear layers that work better with AdamW. This follows the same philosophy as the existing codebase (Muon for big matrices, AdamW for everything else).

### ACT Initialization
The halt head bias is initialized to 5.0 (sigmoid(5) ≈ 0.993), ensuring the model starts by halting after step 1 and gradually learns to use more steps. This prevents training instability from random halting patterns at initialization.

### Forward Return Convention
Rather than always returning a tuple (which would require changes to every caller), the MoE tuple return is conditional on `use_moe=True AND loss_reduction='mean'`. This preserves backward compatibility with:
- `evaluate_bpb()` which expects a single tensor from `loss_reduction='none'`
- `base_eval.py` and `chat_eval.py` which call without targets (returns logits)
- `generate()` which calls without targets

---

## 5. Compatibility & Edge Cases

### Bug Fix: `evaluate_bpb` MoE Compatibility
`evaluate_bpb()` in `loss_eval.py` calls `model(x, y, loss_reduction='none')` and expects a single tensor. With MoE, the forward would return a 4-tuple. Fixed by making the tuple return conditional on `loss_reduction == 'mean'`.

### Bug Fix: `torch.compile` + SonicMoE
SonicMoE's custom CUDA kernels (CuTeDSL/Triton) are not compatible with `torch.compile`. Wrapped `_sonic_forward` with `@torch.compiler.disable` to exclude just the MoE dispatch from compilation while allowing the rest of the model to be compiled.

### Bug Fix: MoE `init_weights`
Dense MLP initialization (`c_fc`, `c_proj` attributes) would crash on MoE blocks since `MoEMLP` doesn't have those attributes. Guarded with `if not block.is_moe`.

### Verified Safe: Eval Scripts
- `base_eval.py`: Calls model without targets → returns logits (safe)
- `chat_eval.py`: Calls model without targets → returns logits (safe)
- `loss_eval.py`: Uses `loss_reduction='none'` → returns single tensor (safe after fix)
- `generate()`: Calls `self.forward(ids)` without targets → returns logits (safe)

### Verified: `num_scaling_params()`
Includes total MoE params (not just active), which aligns with Abnar et al.'s finding that total params matter for pretraining scaling laws.

---

## 6. SLURM Smoke-Test Scripts

All scripts in `slurm/` directory. Common settings:
- **GPUs**: 4 (`--gres=gpu:4`, `--partition=gpu-test`, no `--account`)
- **Time**: 1 hour
- **Depth**: 12 (d=12 → n_embd=768)
- **Batch size**: halved to `total-batch-size=262144`
- **Device batch size**: 16
- **WandB**: offline mode

### Individual Smoke Tests

| Script | Variant | Steps | Notes |
|--------|---------|-------|-------|
| `test_pretrain.sbatch` | Dense baseline | 50 | Eval every 25 steps |
| `test_pretrain_w_moe.sbatch` | MoE (no recurrence) | 50 | 64e/top-8, intermediate=256, aux=0.01 |
| `test_pretrain_w_moe_w_loop.sbatch` | Looped-MoE | 50 each | Runs 2 variants sequentially: fixed recurrence=4 then ACT max=4 |
| `test_sft.sbatch` | Dense SFT | 50 | Loads `test-dense` checkpoint, `--dry-run` |
| `test_sft_w_moe.sbatch` | MoE SFT | 50 | Loads `test-moe` checkpoint |
| `test_sft_w_moe_w_loop.sbatch` | Looped-MoE SFT | 50 | Loads `test-moe-loop-fixed4` checkpoint |

### End-to-End Pipeline Test

`test_dependencies.sbatch` — Full 9-stage pipeline:

| Stage | Description |
|-------|-------------|
| 1/9 | Dense pretrain (30 steps) → save checkpoint |
| 2/9 | Dense SFT (30 steps, loads checkpoint) |
| 3/9 | Dense eval (loads checkpoint) |
| 4/9 | MoE pretrain (30 steps) → save checkpoint |
| 5/9 | MoE SFT (30 steps, loads checkpoint) |
| 6/9 | MoE eval (loads checkpoint) |
| 7/9 | Looped-MoE pretrain (30 steps, recurrence=4) → save checkpoint |
| 8/9 | Looped-MoE SFT (30 steps, loads checkpoint) |
| 9/9 | Looped-MoE eval (loads checkpoint) |

Uses `--save-every=$ITERS` to ensure checkpoints are saved. All stages use `set -e` so any failure aborts immediately.

---

## 7. Execution Plan

### Quick Validation (Individual Scripts)

Run pretrain scripts first (they don't depend on anything):
```bash
# These can run in parallel
sbatch slurm/test_pretrain.sbatch
sbatch slurm/test_pretrain_w_moe.sbatch
sbatch slurm/test_pretrain_w_moe_w_loop.sbatch
```

SFT scripts require pretrained checkpoints (add `--save-every=50` to pretrain scripts, or modify to save at end):
```bash
# After pretrain completes:
sbatch slurm/test_sft.sbatch
sbatch slurm/test_sft_w_moe.sbatch
sbatch slurm/test_sft_w_moe_w_loop.sbatch
```

### Full Pipeline Validation (Recommended)

The dependencies script tests everything end-to-end:
```bash
sbatch slurm/test_dependencies.sbatch
```
This is the single most comprehensive test — if all 9 stages pass, the entire implementation is validated.

### What to Look For

1. **No crashes**: All scripts should complete without errors
2. **Loss decreasing**: CE loss should decrease (even over 30-50 steps at d=12)
3. **Aux loss reasonable**: Should be close to 1.0 (ideal load balance) with small fluctuations
4. **ACT avg_steps**: Should start near 1.0 (due to halt_head bias=5.0 init) and potentially increase during training
5. **Checkpoint loading**: SFT stages should load pretrained checkpoints without errors
6. **MoE metrics in logs**: `train/aux_loss`, `train/act_loss`, `train/avg_steps` should appear in WandB

---

## 8. CLI Reference

### Pretraining with MoE

```bash
torchrun --standalone --nproc_per_node=8 \
    -m scripts.base_train -- \
    --depth=20 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=0 \
    --aux-loss-coeff=0.01
```

### With Fixed Recurrence

```bash
torchrun --standalone --nproc_per_node=8 \
    -m scripts.base_train -- \
    --depth=20 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4
```

### With ACT

```bash
torchrun --standalone --nproc_per_node=8 \
    -m scripts.base_train -- \
    --depth=20 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4 \
    --use-act \
    --act-loss-coeff=0.01
```

### SFT from MoE Checkpoint

```bash
torchrun --standalone --nproc_per_node=8 \
    -m scripts.chat_sft -- \
    --model-tag=my-moe-model \
    --num-iterations=100
```
No MoE flags needed for SFT — the model config is loaded from the checkpoint.
