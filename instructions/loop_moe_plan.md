# Looped-MoE: Recurrent Depth via Adaptive Mixture-of-Experts in nanochat

## Research Proposal & Implementation Guide

**Authors**: [Your Name]  
**Date**: February 2026  
**Base Codebase**: [karpathy/nanochat](https://github.com/karpathy/nanochat) (fork)  
**Key Dependencies**: [Dao-AILab/sonic-moe](https://github.com/Dao-AILab/sonic-moe), [cat-state/modded-nanogpt-moe](https://github.com/cat-state/modded-nanogpt-moe)

---

## 1. Motivation & Hypothesis

### 1.1 The Test-Time Compute Problem

Test-time compute (chain-of-thought, beam search, etc.) is known to improve LLM capabilities. By allowing a model to generate CoT tokens, we are effectively drawing information from compressed weights into the explicit in-context window, where attention can select and combine relevant pieces to produce better answers. However, CoT is expensive: it requires autoregressively generating many tokens, each of which costs a full forward pass through the entire network. There must be a more efficient way to "think deeper" without generating more tokens.

### 1.2 MoE as Sparsified Knowledge

Mixture-of-Experts (MoE) provides a separate but related insight. If we consider the MLP layers as the primary "knowledge store" in a transformer (with attention serving to diffuse and route information across positions), then MoE sparsifies that store. The premise: for any given input, only a fraction of the MLP's parameters are actually needed. MoE makes this explicit — a router selects the top-K relevant experts, and only those experts compute. This gives us more total parameters (more knowledge capacity) at roughly the same per-token FLOPs as a dense model.

### 1.3 The Novel Hypothesis: Looped-MoE

What if, instead of spending compute on generating CoT tokens, we spend compute on **recurring through the MoE block multiple times per token**? Each recurrence allows the router to select *different* experts, effectively giving the model more "depth" of processing per token without adding more transformer layers or generating more tokens.

We call this **Looped-MoE**. The loop operates in two modes:

1. **Fixed recurrence**: A hyperparameter N determines how many times each token passes through the MoE block. Simple, deterministic, no learnable overhead.
2. **Adaptive recurrence (ACT)**: The model learns *per-token* whether to continue looping or halt, using an Adaptive Computation Time mechanism. "Easy" tokens halt early; "hard" tokens get more compute. This is a form of **token-level dynamic depth**.

The central research questions are:

- Does MoE pretraining in nanochat beat dense pretraining at iso-active-FLOPs?
- Does looped-MoE improve pretraining and/or SFT metrics?
- Does adaptive depth (ACT) outperform fixed depth?
- Can inter-recurrence attention further improve the looped-MoE?
- Is stochastic expert sampling over multiple iterations a viable alternative to top-K?

---

## 2. nanochat Architecture Recap

### 2.1 Model Structure

nanochat's GPT is controlled by a single dial: `--depth` (= `d`).

| Parameter | Value |
|-----------|-------|
| `n_layer` | `d` |
| `n_embd` (model_dim) | `d × 64` |
| `head_dim` | 128 (constant) |
| `num_heads` | `⌈n_embd / 128⌉` |
| `vocab_size` | 65,536 |
| `sequence_len` | 2,048 |

### 2.2 The Dense MLP

Each transformer block contains an MLP with:
- **Expansion ratio**: 4× (i.e., `intermediate_dim = 4 * n_embd`)
- **Activation**: ReLU² (`relu(x)^2`)
- **Architecture**: `Linear(n_embd → 4*n_embd) → ReLU² → Linear(4*n_embd → n_embd)`
- **No bias**, no learnable norm parameters

For depth `d`, MLP parameter count per layer:
```
params_mlp = 2 × n_embd × (4 × n_embd) = 8 × n_embd²
           = 8 × (64d)² = 32,768 × d²
```

### 2.3 Experimental Scales

We use a **two-phase strategy**: fast iteration at small scale, then definitive runs at medium scale. All runs on the **Princeton PLI cluster** (8× H100 per node, no internet on compute nodes).

**Phase 1 — Test runs (d=12):** All research questions are tested here first. ~6 min pretraining per dense run allows rapid iteration.

**Phase 2 — Main runs (d=20):** The winning configurations from Phase 1 are re-run at this scale for definitive results. ~3 hrs pretraining on 8×H100.

| Property | d=12 (test) | d=20 (main) |
|----------|:-----------:|:-----------:|
| `n_embd` | 768 | 1,280 |
| `num_heads` | 6 | 10 |
| Dense params (total) | ~125M | ~561M |
| MLP params/layer | 4.7M | 13.1M |
| MoE params/layer (64e) | 37.7M | 110.1M |
| MoE total params | ~577M | ~2.6B |
| expert_intermediate | 256 | 448 |
| G (Ludziejewski) | 12.0 | 11.4 |
| Batch size | 524,288 tokens/step | 524,288 tokens/step |
| Training tokens (D:N=8) | ~1B | ~4.5B |
| Training time (dense) | ~6 min on 8×H100 | ~3 hrs on 8×H100 |
| Training cost (dense) | ~$2.40 | ~$72 |

### 2.4 Optimizers

- **Muon**: For all weight matrices (attention projections, MLP weights). Uses Newton-Schulz iterations for gradient normalization.
- **AdamW**: For embedding and unembedding layers only.
- **LR schedule**: Linear warmup → constant → linear warmdown.
- **LR scaling**: `1/√(n_embd / 768)` — larger models get smaller LRs.

### 2.5 Evaluation Metrics

| Stage | Metric | Description |
|-------|--------|-------------|
| Pretraining | **val_bpb** | Validation bits-per-byte. Tokenizer-invariant loss. Lower is better. |
| Pretraining | **CORE** | DCLM aggregate over 22 autocompletion benchmarks. 0–1, higher is better. GPT-2 target: 0.2565. |
| SFT | **ChatCORE** | Baseline-subtracted aggregate of ARC-E, ARC-C, MMLU, GSM8K, HumanEval. 0–1, higher is better. |
| SFT | **ARC-Easy** | Multiple-choice science quiz. Random baseline ~25%. |
| SFT | **ARC-Challenge** | Harder MC science quiz. Random ~25%. |
| SFT | **MMLU** | Multi-domain MC knowledge quiz. Random ~25%. |
| SFT | **GSM8K** | Grade school math, exact numerical answer. Baseline 0%. |
| SFT | **HumanEval** | Python code generation. Baseline 0%. |

---

## 3. MoE Scaling Literature & Design Decisions

### 3.0 Key Scaling Law References

Before designing our MoE config, we reviewed the major MoE scaling law papers to ground our choices:

1. **Ludziejewski et al. (2024) — "Scaling Laws for Fine-Grained MoE"** (ICML 2024). Introduced *granularity* G = 4·d_model / d_expert as a first-class hyperparameter. Core findings: (a) The standard practice of expert_size = FFN_size (G=1) is suboptimal at nearly any compute budget. (b) Increasing granularity consistently helps, following a power law with diminishing returns. (c) MoE always beats dense at optimal granularity. (d) The MoE advantage *grows* with scale, not shrinks.

2. **Abnar et al. / Apple (2025) — "Parameters vs FLOPs"** (ICML 2025, Best Paper). Key findings: (a) During pretraining, **total parameter count matters more** than FLOPs per token — this is where MoE's benefit comes from. (b) During downstream/inference, FLOPs per token matters more. (c) There is an optimal sparsity for any given budget. (d) Compute-optimal MoE models have MORE total params with FEWER active params as budget grows. (e) **Constraining MoE to iso-total-params vs dense defeats MoE's purpose.** The correct comparison is iso-active-FLOPs.

3. **"Towards Greater Leverage" (2025)** — Most actionable for config selection. Key findings: (a) Granularity vs loss follows a **U-shape** — there IS an optimum. Too coarse = poor specialization; too fine = routing noise. (b) Optimal G ≈ 12 (in their definition G = 2·d_model/d_expert), stable across budgets. (c) **"Poor load balancing shifts the optimal point toward coarser granularities"** — important for our small-scale experiments. (d) 1 shared expert is sufficient and optimal at large scale.

4. **DeepSeekMoE (2024)** — Practical validation at scale: 64 routed experts + 2 shared, each expert 0.25× FFN size (G=4 in Ludziejewski, G=2 in TGL), top-6 routing. They note: *"an even finer expert segmentation granularity is not employed due to potential issues."*

5. **"Towards a Comprehensive Scaling Law of MoE" (2025)** — Joint scaling over 5 factors. Confirms U-shape for granularity and that shared experts significantly help.

**Critical insight from the literature: iso-total-params is the wrong comparison for MoE.** The Apple paper (Abnar et al.) directly shows that total parameter count is where MoE's pretraining benefit comes from. The correct comparison is **iso-active-FLOPs** (same per-token compute as dense, more total stored knowledge).

### 3.1 Design: Iso-Active-FLOPs MoE

**Constraint**: Per-token active FLOPs of the MoE layer must equal the dense MLP FLOPs. This is the standard MoE comparison used across the literature. The MoE model will have more total parameters (8× in our config) — this is by design, not a bug.

**Fixed MoE hyperparameters** (constant across all depths):
- `num_experts = 64` (routed experts)
- `top_k = 8` (experts activated per token)
- Activation: SwiGLU (used by SonicMoE; industry standard for MoE)

#### 3.1.1 Deriving expert_intermediate from iso-active-FLOPs

**Dense MLP (nanochat, ReLU²):**
```
Architecture: Linear(n_embd → 4·n_embd) → ReLU² → Linear(4·n_embd → n_embd)
Forward FLOPs = 2 × n_embd × (4 × n_embd) = 8 × n_embd²
```

**SwiGLU Expert:**
```
Architecture: gate(n_embd → expert_inter), up(n_embd → expert_inter), down(expert_inter → n_embd)
Forward FLOPs per expert = 3 × n_embd × expert_inter
Active FLOPs = top_k × 3 × n_embd × expert_inter
```

**Setting them equal:**
```
top_k × 3 × n_embd × expert_inter = 8 × n_embd²
8 × 3 × expert_inter = 8 × n_embd
expert_inter = n_embd / 3
```

#### 3.1.2 The Universal Scaling Rule

> **expert_intermediate = n_embd / 3 = (d × 64) / 3**

This is depth-invariant in ratio form. Since `n_embd = d × 64`, expert_intermediate scales linearly with d. The expert width is always 1/12th of the dense MLP intermediate dim (which is 4·n_embd).

#### 3.1.3 Full Configuration Table Across Depths

| d | n_embd | Dense inter (4×) | expert_inter (÷3) | Aligned to 64 | G (Ludziejewski: 4·n/d_e) | G (TGL: 2·n/d_e) | Total MoE params/layer | × Dense |
|:-:|:------:|:----------------:|:-----------------:|:--------------:|:--------------------------:|:-----------------:|:---------------------:|:-------:|
| 8 | 512 | 2,048 | 170.7 | **192** | 10.7 | 5.3 | 18.9M | 8× |
| 12 | 768 | 3,072 | 256.0 | **256** ✓ | 12.0 | 6.0 | 37.7M | 8× |
| 16 | 1,024 | 4,096 | 341.3 | **320** | 12.8 | 6.4 | 62.9M | 8× |
| 20 | 1,280 | 5,120 | 426.7 | **448** | 11.4 | 5.7 | 110.1M | 8× |
| 24 | 1,536 | 6,144 | 512.0 | **512** ✓ | 12.0 | 6.0 | 151.0M | 8× |
| 26 | 1,664 | 6,656 | 554.7 | **576** | 11.6 | 5.8 | 184.1M | 8× |
| 32 | 2,048 | 8,192 | 682.7 | **704** | 11.6 | 5.8 | 277.0M | 8× |

The "Aligned to 64" column rounds to the nearest multiple of 64 for GPU memory/tile alignment (SonicMoE's Grouped GEMM kernels prefer tile-aligned dimensions). d=12 and d=24 land perfectly clean.

**Notes on the alignment column**: When `n_embd` is not divisible by 3, we round `expert_intermediate` to the nearest multiple of 64. This introduces a small FLOPs mismatch (±5%), which is negligible for training but keeps kernels efficient. Claude Code should use the aligned values.

#### 3.1.4 Granularity Sanity Check

Our G values across depths:
- **Ludziejewski definition** (G = 4·n_embd/expert_inter): ranges 10.7–12.8, centered on ~12
- **"Towards Greater Leverage" definition** (G = 2·n_embd/expert_inter): ranges 5.3–6.4, centered on ~6

How does this compare to the literature's recommendations?

| Source | Recommended G (their def) | Our G (their def) | Verdict |
|--------|:-------------------------:|:-----------------:|:-------:|
| Ludziejewski et al. | Higher is better (power law, diminishing returns) | 10.7–12.8 | ✓ Well into "good" regime |
| "Towards Greater Leverage" | Optimal ≈ 12 (U-shape) | 5.3–6.4 | Slightly coarser than their optimum |
| DeepSeek-MoE | G=4 (Ludz.) / G=2 (TGL) | 3× finer than DeepSeek | ✓ More granular than DeepSeek |

We are slightly coarser than TGL's optimum of G=12 (their definition). However, TGL also found that **"poor load balancing shifts the optimal point toward coarser granularities"**. At our small experimental scale (d=12, ~125M dense params), routing will be noisier than at 30B+, so being slightly coarser is protective. We are right at Ludziejewski's sweet spot.

For the **looped-MoE hypothesis**, coarser experts are preferable: each recurrence step does more meaningful computation. If experts are too narrow, recurring through them amplifies noise rather than extracting deeper knowledge.

#### 3.1.5 Parameter & FLOPs Summary (d=12 primary config)

```
Dense MLP per layer:
  Params:      8 × 768² = 4,718,592 (~4.7M)
  FLOPs (fwd): 8 × 768² = 4,718,592

MoE per layer (64 experts, top-8, intermediate=256):
  Params per expert:    3 × 768 × 256 = 589,824
  Total MoE params:     64 × 589,824 = 37,748,736 (~37.7M) = 8× dense
  Active FLOPs (fwd):   8 × 3 × 768 × 256 = 4,718,592 = MATCHES DENSE ✓

Total model at d=12:
  Dense: ~125M params
  MoE:   ~125M (non-MLP) + 12 layers × 37.7M (MoE) = ~577M params
  Active FLOPs per token: identical to dense
```

#### 3.1.6 Code: Computing expert_intermediate from depth

```python
def get_moe_config(depth: int, num_experts: int = 64, top_k: int = 8) -> dict:
    """
    Derive MoE configuration from nanochat depth parameter.
    Maintains iso-active-FLOPs with dense MLP.
    
    Rule: expert_intermediate = n_embd / 3, aligned to nearest multiple of 64.
    Fixed: 64 routed experts, top-8 per token, SwiGLU activation.
    """
    n_embd = depth * 64
    # exact: n_embd / 3, aligned to nearest multiple of 64
    expert_intermediate_exact = n_embd / 3
    expert_intermediate = round(expert_intermediate_exact / 64) * 64
    # Ensure minimum viable size
    expert_intermediate = max(expert_intermediate, 64)

    return {
        'num_experts': num_experts,
        'num_experts_per_tok': top_k,
        'expert_intermediate': expert_intermediate,
        'hidden_size': n_embd,
        # Derived info (for logging / verification)
        'granularity_ludziejewski': round(4 * n_embd / expert_intermediate, 1),
        'granularity_tgl': round(2 * n_embd / expert_intermediate, 1),
        'total_moe_params_per_layer': num_experts * 3 * n_embd * expert_intermediate,
        'active_flops_per_token': top_k * 3 * n_embd * expert_intermediate,
        'dense_flops_per_token': 8 * n_embd ** 2,
        'flops_match_ratio': (top_k * 3 * n_embd * expert_intermediate) / (8 * n_embd ** 2),
    }
```

### 3.2 SonicMoE Integration

SonicMoE provides a drop-in `MoE` module:

```python
from sonicmoe import MoE, KernelBackendMoE
from sonicmoe.enums import ActivationType

# Example for d=12 (n_embd=768, expert_intermediate=256)
moe_layer = MoE(
    num_experts=64,
    num_experts_per_tok=8,
    hidden_size=768,           # n_embd
    intermediate_size=256,     # expert_intermediate = n_embd / 3
    activation_function=ActivationType.SWIGLU,
    add_bias=False,
    std=0.02,
)

# Forward: output, aux_loss = moe_layer(x, kernel_backend_moe=KernelBackendMoE.sonicmoe)
```

SonicMoE prerequisites:
- NVIDIA Hopper GPUs (H100/H200)
- CUDA 12.9+
- Python 3.12+
- PyTorch 2.7+

### 3.3 The `MoEMLP` Module

```python
class MoEMLP(nn.Module):
    """
    Drop-in replacement for the dense MLP in nanochat's GPT Block.
    Wraps SonicMoE and adds Looped-MoE / ACT support.
    """
    def __init__(
        self,
        hidden_size: int,           # n_embd
        num_experts: int = 64,
        num_experts_per_tok: int = 8,
        expert_intermediate: int = None,  # If None, auto-derived as hidden_size // 3 aligned to 64
        max_recurrence_steps: int = 1,   # 1 = no looping
        use_act: bool = False,           # adaptive computation time
        aux_loss_coeff: float = 0.01,
        act_loss_coeff: float = 0.01,    # ponder cost penalty
    ):
        super().__init__()
        self.max_steps = max_recurrence_steps
        self.use_act = use_act
        self.aux_loss_coeff = aux_loss_coeff
        self.act_loss_coeff = act_loss_coeff

        # Auto-derive expert_intermediate if not provided
        if expert_intermediate is None:
            expert_intermediate = round((hidden_size / 3) / 64) * 64
            expert_intermediate = max(expert_intermediate, 64)

        self.moe = MoE(
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            hidden_size=hidden_size,
            intermediate_size=expert_intermediate,
            activation_function=ActivationType.SWIGLU,
            add_bias=False,
            std=0.02,
        )

        # ACT halting head (only if adaptive)
        if use_act or max_recurrence_steps > 1:
            self.halt_head = nn.Linear(hidden_size, 1)
            # Initialize to strongly favor halting on step 1
            nn.init.zeros_(self.halt_head.weight)
            nn.init.constant_(self.halt_head.bias, 5.0)  # sigmoid(5) ≈ 0.993

            # Fixed sinusoidal step embeddings (not learned)
            self.register_buffer(
                'step_embeds',
                self._make_step_embeddings(max_recurrence_steps, hidden_size)
            )

    @staticmethod
    def _make_step_embeddings(max_steps, dim):
        """Fixed sinusoidal embeddings for recurrence step index."""
        pe = torch.zeros(max_steps, dim)
        position = torch.arange(0, max_steps, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe  # [max_steps, dim]

    def forward(self, x, kernel_backend=KernelBackendMoE.sonicmoe):
        """
        Args:
            x: [B*T, D] or [T, D] — flattened hidden states
        Returns:
            output: same shape as x
            total_aux_loss: scalar, accumulated aux loss over all recurrence steps
            act_loss: scalar, ponder cost (0 if not using ACT)
            avg_steps: scalar, mean number of recurrence steps taken
        """
        total_aux_loss = 0.0

        # Fast path: no looping
        if self.max_steps == 1:
            output, aux_loss = self.moe(x, kernel_backend_moe=kernel_backend)
            return output, aux_loss * self.aux_loss_coeff, torch.tensor(0.0), 1.0

        # === Fixed recurrence (no ACT) ===
        if not self.use_act:
            for step in range(self.max_steps):
                x, aux_loss = self.moe(x, kernel_backend_moe=kernel_backend)
                total_aux_loss = total_aux_loss + aux_loss
            # Normalize aux_loss across steps to keep scale consistent
            total_aux_loss = total_aux_loss / self.max_steps
            return x, total_aux_loss * self.aux_loss_coeff, torch.tensor(0.0), float(self.max_steps)

        # === Adaptive Computation Time (ACT) ===
        halting_prob = torch.zeros(x.shape[0], 1, device=x.device)
        remainders = torch.zeros(x.shape[0], 1, device=x.device)
        n_updates = torch.zeros(x.shape[0], 1, device=x.device)
        output = torch.zeros_like(x)

        for step in range(self.max_steps):
            # Compute halting probability conditioned on step
            step_embed = self.step_embeds[step].unsqueeze(0).expand_as(x)
            h = torch.sigmoid(self.halt_head(x + step_embed))  # [N, 1]

            # MoE forward
            x_new, aux_loss = self.moe(x, kernel_backend_moe=kernel_backend)
            total_aux_loss = total_aux_loss + aux_loss

            # ACT logic
            still_running = (halting_prob < 1.0).float()

            # Weight for this step's contribution
            new_halted = (halting_prob + h >= 1.0).float() * still_running
            still_running_after = still_running * (1.0 - new_halted)

            weight = h * still_running_after + (1.0 - halting_prob) * new_halted

            output = output + weight * x_new
            halting_prob = halting_prob + h * still_running
            n_updates = n_updates + still_running

            # Update x for next iteration (only for still-running tokens)
            x = torch.where(still_running.bool(), x_new, x)

            if (still_running_after == 0).all():
                break

        # Ponder cost: penalize using more steps
        act_loss = n_updates.mean() * self.act_loss_coeff

        # Normalize aux_loss by actual average steps
        avg_steps = n_updates.mean().item()
        total_aux_loss = total_aux_loss / max(step + 1, 1)

        return output, total_aux_loss * self.aux_loss_coeff, act_loss, avg_steps
```

### 3.4 Auxiliary Loss Coefficient Search

The auxiliary (load-balancing) loss encourages even expert utilization. SonicMoE computes this internally and returns it alongside the output. The coefficient `α` scales its contribution to the total loss:

```
total_loss = ce_loss + α × aux_loss
```

We sweep **three values**: `α ∈ {0.001, 0.01, 0.1}`

Rationale:
- `α = 0.001`: Minimal balancing. Risk: expert collapse (some experts never activated).
- `α = 0.01`: Standard value used in Switch Transformer, ST-MoE, DeepSeek-V2.
- `α = 0.1`: Aggressive balancing. Risk: aux loss dominates, hurting language modeling.

**For the recurrent/looped case**: aux loss must be computed over expert usage counts **aggregated across all recurrence steps within a batch**, not per-step. This ensures that if expert A is used heavily at step 1 but rarely at step 3, the total budget is still balanced. The implementation accumulates aux_loss across steps and normalizes by `max_steps`.

### 3.5 Integrating into nanochat's Block

In `nanochat/gpt.py`, the `Block` class currently looks approximately like:

```python
class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        # Attention sub-layer
        self.attn = CausalSelfAttention(config)
        # MLP sub-layer
        self.mlp = MLP(config)  # ← Replace this

    def forward(self, x):
        x = x + self.attn(norm(x))
        x = x + self.mlp(norm(x))  # ← MoEMLP returns (output, aux_loss, act_loss, avg_steps)
        return x
```

Modification:
```python
class Block(nn.Module):
    def __init__(self, config, layer_idx, use_moe=False, moe_config=None):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        if use_moe and moe_config is not None:
            self.mlp = MoEMLP(
                hidden_size=config.n_embd,
                num_experts=moe_config['num_experts'],       # 64
                num_experts_per_tok=moe_config['num_experts_per_tok'],  # 8
                expert_intermediate=moe_config['expert_intermediate'],  # auto-derived: n_embd/3 aligned to 64
                max_recurrence_steps=moe_config.get('max_recurrence_steps', 1),
                use_act=moe_config.get('use_act', False),
                aux_loss_coeff=moe_config.get('aux_loss_coeff', 0.01),
                act_loss_coeff=moe_config.get('act_loss_coeff', 0.01),
            )
            self.is_moe = True
        else:
            self.mlp = MLP(config)
            self.is_moe = False

    def forward(self, x):
        x = x + self.attn(norm(x))
        mlp_input = norm(x)
        if self.is_moe:
            B, T, D = mlp_input.shape
            mlp_flat = mlp_input.reshape(-1, D)
            mlp_out, aux_loss, act_loss, avg_steps = self.mlp(mlp_flat)
            x = x + mlp_out.reshape(B, T, D)
            return x, aux_loss, act_loss, avg_steps
        else:
            x = x + self.mlp(mlp_input)
            return x, 0.0, 0.0, 0.0
```

The GPT `forward()` method accumulates `aux_loss` and `act_loss` across all layers and adds them to the CE loss.

### 3.6 Logging (Inspired by cat-state/modded-nanogpt-moe)

Following the modded-nanogpt-moe repo's comprehensive logging approach, we track:

| Metric | Logged per step | Description |
|--------|:-:|-------------|
| `loss/total` | ✓ | CE + aux + ACT losses combined |
| `loss/ce` | ✓ | Cross-entropy loss only |
| `loss/aux` | ✓ | Load-balancing auxiliary loss |
| `loss/act_ponder` | ✓ | ACT ponder cost (0 if fixed/no recurrence) |
| `moe/avg_steps` | ✓ | Mean recurrence steps across all layers |
| `moe/expert_utilization` | Every N steps | Fraction of experts receiving >0 tokens |
| `moe/load_balance_cv` | Every N steps | Coefficient of variation of expert loads |
| `moe/tokens_per_expert_hist` | Every N steps | Histogram of token counts per expert |
| `val/bpb` | Eval | Validation bits-per-byte |
| `val/core` | Eval | DCLM CORE score |
| `val/loss` | Eval | Validation CE loss |
| `sft/arc_easy` | SFT eval | ARC-Easy accuracy |
| `sft/arc_challenge` | SFT eval | ARC-Challenge accuracy |
| `sft/mmlu` | SFT eval | MMLU accuracy |
| `sft/gsm8k` | SFT eval | GSM8K accuracy |
| `sft/humaneval` | SFT eval | HumanEval pass@1 |
| `sft/chatcore` | SFT eval | ChatCORE aggregate |

All logged to wandb under project `nanochat-looped-moe`. **Note:** PLI compute nodes have no internet, so wandb runs in offline mode (`WANDB_MODE=offline`). Sync runs from the login node after job completion: `wandb sync wandb/offline-run-*`.

---

## 4. Task 1 Experiments: Dense vs MoE Baselines

### 4.1 Experiment Matrix

**Phase 1 (test, d=12):** All experiments run here first for rapid iteration (~6 min pretrain each).

| Run ID | Type | Config | Aux Coeff | Stages |
|--------|------|--------|:---------:|--------|
| `dense-baseline` | Dense MLP | Standard nanochat d=12 | — | Pretrain + SFT |
| `moe-aux0.001` | MoE (64e/8k) | SwiGLU, intermediate=256 | 0.001 | Pretrain + SFT |
| `moe-aux0.01` | MoE (64e/8k) | SwiGLU, intermediate=256 | 0.01 | Pretrain + SFT |
| `moe-aux0.1` | MoE (64e/8k) | SwiGLU, intermediate=256 | 0.1 | Pretrain + SFT |

**Phase 2 (main, d=20):** Best aux coeff from Phase 1, plus dense baseline.

| Run ID | Type | Config | Aux Coeff | Stages |
|--------|------|--------|:---------:|--------|
| `main-dense-baseline` | Dense MLP | Standard nanochat d=20 | — | Pretrain + SFT |
| `main-moe-best` | MoE (64e/8k) | SwiGLU, intermediate=448 | α* (from Phase 1) | Pretrain + SFT |

**Metrics to record per run**:

| | val_bpb | CORE | ARC-E | ARC-C | MMLU | GSM8K | HumanEval | ChatCORE |
|--|:-------:|:----:|:-----:|:-----:|:----:|:-----:|:---------:|:--------:|
| Pretrain | ✓ | ✓ | | | | | | |
| SFT | | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 4.2 Expected Outcomes

At iso-active-FLOPs, the MoE model has 8× more total parameters than dense (~577M vs ~125M at d=12), but the same per-token compute. Based on the literature:

- **Abnar et al. (2025)**: MoE should outperform dense at pretraining because more total parameters = more capacity for memorization and pattern storage.
- **Ludziejewski et al. (2024)**: At our granularity (G≈12), we are in the optimal range. MoE should consistently beat dense.
- **Caveat (Jelassi et al.)**: MoE excels at memorization tasks but may saturate on *reasoning* tasks compared to dense at iso-total-params. Since we compare at iso-FLOPs (MoE has more params), this should not be an issue.

We expect **MoE to beat dense on val_bpb and CORE** at pretraining. The more interesting question is whether looped-MoE (Task 2) provides further gains on top of standard MoE.

---

## 5. Task 2: Looped-MoE Experiments

### 5.1 Setup

Take the **best aux_loss coefficient** from Task 1 (call it `α*`). All looped-MoE runs use this coefficient.

### 5.2 Phase 1 (test, d=12) — Full Sweep

All looped-MoE variants tested at d=12 for fast iteration:

| Run ID | Recurrence | ACT? | Max Steps | Stages |
|--------|:----------:|:----:|:---------:|--------|
| `moe-best` | 1 (no loop) | No | 1 | Pretrain (from Task 1) |
| `loop-fixed-2` | Fixed 2 | No | 2 | Pretrain + SFT |
| `loop-fixed-4` | Fixed 4 | No | 4 | Pretrain + SFT |
| `loop-fixed-8` | Fixed 8 | No | 8 | Pretrain + SFT |
| `loop-act-8` | Adaptive | Yes | 8 | Pretrain + SFT |

**SFT-only depth** (does depth help only at SFT?):

| Run ID | Base Model | Recurrence | ACT? | Max Steps |
|--------|------------|:----------:|:----:|:---------:|
| `sft-moe-base` | moe-best | 1 (no loop) | No | 1 |
| `sft-act-8` | moe-best | Adaptive | Yes | 8 |

### 5.3 Phase 2 (main, d=20) — Winning Configs Only

Based on Phase 1 results, promote the best 2-3 configurations to d=20. Expected candidates:

| Run ID | Config | Stages |
|--------|--------|--------|
| `main-dense-baseline` | Dense d=20 (from Task 1 Phase 2) | Pretrain + SFT |
| `main-moe-best` | MoE d=20, no recurrence (from Task 1 Phase 2) | Pretrain + SFT |
| `main-loop-best` | Best fixed-N or ACT from Phase 1 | Pretrain + SFT |
| `main-sft-act` | MoE pretrained, ACT at SFT only (if Phase 1 shows SFT-only depth helps) | SFT |

### 5.4 Key Metrics to Compare

For each run, we compare:
- **Pretraining**: val_bpb (lower is better), CORE (higher is better), wall-clock time, tokens/sec
- **SFT**: ChatCORE and all sub-metrics
- **Looped-MoE specific**: avg_steps (for ACT runs), act_ponder_loss, expert_utilization

---

## 6. Task 3: Advanced Depth Formulations

### 6.1 Inter-Recurrence Attention

Between recurrence steps i → i+1, insert a lightweight attention step that re-diffuses information across the sequence:

```python
class RecurrenceAttention(nn.Module):
    """Lightweight attention for inter-recurrence information diffusion."""
    def __init__(self, hidden_size, num_heads=4, head_dim=32):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim
        self.qkv = nn.Linear(hidden_size, 3 * inner_dim, bias=False)
        self.out_proj = nn.Linear(inner_dim, hidden_size, bias=False)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, -1)
        return self.out_proj(out)
```

This module is designed to be **extensible** for other attention variants:

```python
class RecurrenceAttention(nn.Module):
    """Extensible inter-recurrence attention."""
    def __init__(self, hidden_size, attn_type='standard', **kwargs):
        super().__init__()
        self.attn_type = attn_type

        if attn_type == 'standard':
            self._init_standard(hidden_size, **kwargs)
        elif attn_type == 'swa':  # Sliding Window Attention
            self._init_swa(hidden_size, **kwargs)
        elif attn_type == 'gated_delta':
            self._init_gated_delta(hidden_size, **kwargs)
        elif attn_type == 'mamba2':
            self._init_mamba2(hidden_size, **kwargs)
        else:
            raise ValueError(f"Unknown attn_type: {attn_type}")

    # ... implementations for each variant ...
```

The attention is **fixed dimension** (lightweight — e.g., 4 heads × 32 dim = 128 inner dim, regardless of model size) to keep the overhead small relative to the MoE compute.

### 6.2 Stochastic Expert Sampling (Alternative to Top-K)

Instead of top-K deterministic selection, we **sample** K experts per token per recurrence step, then aggregate across all D steps:

```python
def stochastic_moe_forward(self, x, max_steps):
    """
    At each recurrence step, sample K experts from the router distribution.
    Aggregate outputs across D steps using normalized probabilities.
    """
    all_outputs = []
    all_weights = []

    for step in range(max_steps):
        # Router logits
        logits = self.router(x)  # [N, num_experts]
        probs = F.softmax(logits, dim=-1)

        # Sample K experts (with replacement allowed across steps)
        indices = torch.multinomial(probs, self.num_experts_per_tok, replacement=False)
        selected_probs = torch.gather(probs, 1, indices)  # [N, K]

        # Compute expert outputs for selected experts
        expert_out = self._compute_selected_experts(x, indices)  # [N, K, D]

        all_outputs.append(expert_out)    # list of [N, K, D]
        all_weights.append(selected_probs)  # list of [N, K]

    # Stack: [N, D*K, hidden] and [N, D*K]
    all_outputs = torch.cat(all_outputs, dim=1)
    all_weights = torch.cat(all_weights, dim=1)

    # Normalize weights across all D*K selections
    all_weights = all_weights / all_weights.sum(dim=1, keepdim=True)

    # Weighted sum
    output = (all_outputs * all_weights.unsqueeze(-1)).sum(dim=1)
    return output
```

This gives a **broader coverage** of the expert space: over D=8 steps with K=8 per step, we potentially touch up to 64 unique experts (the entire set!) per token, vs 8 with standard top-K. The stochastic sampling also provides natural exploration during training.

### 6.3 Task 3 Experiments (Conditional on Task 2 Results)

If Task 2 shows that depth helps **only during SFT** (or helps more during SFT), run these at **d=12 first**, then promote winners to **d=20**:

**Phase 1 (test, d=12):**

| Run ID | Variant | Description |
|--------|---------|-------------|
| `sft-act-attn-std` | ACT + Standard Attention | Inter-recurrence causal attention between MoE steps |
| `sft-act-attn-swa` | ACT + SWA | Sliding window attention (window=512) between steps |
| `sft-act-stochastic` | Stochastic Expert Sampling | Sample K experts D times, weighted average |

**Phase 2 (main, d=20):** Best variant from above.

---

## 7. Implementation Plan: Fork & Dependencies

### 7.1 Repository Setup

```bash
# Fork nanochat
git clone git@github.com:karpathy/nanochat.git nanochat-looped-moe
cd nanochat-looped-moe
git checkout -b feature/looped-moe

# Add sonic-moe as dependency
git submodule add https://github.com/Dao-AILab/sonic-moe.git third_party/sonic-moe

# Update pyproject.toml to include sonic-moe
```

### 7.2 Dependency Updates (pyproject.toml)

Add to `[project.dependencies]`:
```toml
[project.dependencies]
# ... existing nanochat deps ...
sonicmoe = {path = "third_party/sonic-moe", develop = true}
# OR if installing from source separately:
# sonic-moe requires: CUDA 12.9+, PyTorch 2.7+, Python 3.12+
```

**Compatibility notes**:
- nanochat uses `torch.compile` — sonic-moe kernels need to be compatible. The CuTeDSL/Triton kernels may need `torch.compiler.disable` wrappers.
- nanochat uses bfloat16 throughout — sonic-moe supports this natively.
- Muon optimizer needs to be extended to handle MoE router weights (these should go to AdamW, not Muon, since the router is not a standard weight matrix).

### 7.3 New Files

```
nanochat-looped-moe/
├── nanochat/
│   ├── gpt.py              # Modified: Block accepts MoE config
│   ├── moe.py              # NEW: MoEMLP, RecurrenceAttention, StochasticMoE
│   ├── act.py              # NEW: ACT halting logic
│   └── ...
├── scripts/
│   ├── base_train.py       # Modified: --use-moe, --moe-config flags
│   ├── chat_sft.py         # Modified: same MoE flags
│   └── ...
├── runs/
│   ├── task1_dense.sh       # Dense baseline
│   ├── task1_moe_sweep.sh   # MoE aux-loss sweep
│   ├── task2_looped.sh      # Looped-MoE experiments
│   ├── task3_advanced.sh    # Advanced depth formulations
│   └── ...
├── slurm/
│   ├── pretrain.sbatch                  # Production pretrain (8 GPU, pli partition)
│   ├── sft.sbatch                       # Production SFT
│   ├── pipeline.sh                      # Dependency chain: pretrain → SFT
│   ├── sweep.sbatch                     # Array job for aux-loss sweep
│   ├── test_pretrain.sbatch             # Smoke test: dense pretrain (4 GPU, gpu-test)
│   ├── test_pretrain_w_moe.sbatch       # Smoke test: MoE pretrain
│   ├── test_pretrain_w_moe_w_loop.sbatch # Smoke test: MoE + recurrence pretrain
│   ├── test_sft.sbatch                  # Smoke test: dense SFT
│   ├── test_sft_w_moe.sbatch           # Smoke test: MoE SFT
│   ├── test_sft_w_moe_w_loop.sbatch    # Smoke test: MoE + recurrence SFT
│   └── test_dependencies.sh            # Smoke test: full pretrain → SFT chain
└── third_party/
    └── sonic-moe/           # Git submodule
```

---

## 8. SLURM Scripts for Princeton PLI Cluster

**PLI cluster constraints:**
- **No internet on compute nodes.** All dependencies must be pre-installed in the venv on the login node. `wandb` runs in offline mode; sync logs manually from the login node after jobs complete (`wandb sync wandb/offline-run-*`).
- **SLURM conventions:** `--partition=pli`, `--account=llm_explore`, `--gres=gpu:N` for GPU allocation, `set -e` after SBATCH headers.
- **Environment pattern** (consistent across ALL sbatch files):
  ```bash
  set -e
  cd /path/to/nanochat-looped-moe
  source .venv/bin/activate
  export WANDB_MODE=offline
  export TRANSFORMERS_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  ```
- **Hardware:** 8× H100 per node (Hopper architecture, required for SonicMoE).
- **Setup (run once on login node, which has internet):**
  ```bash
  cd /scratch/gpfs/$USER/nanochat-looped-moe
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt          # includes sonic-moe, torch, etc.
  # Pre-download any HF models/tokenizers needed
  python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('...')"
  ```

### 8.1 Smoke Tests (gpu-test partition, 4 GPUs, 1 hr)

These scripts validate that the full pipeline works end-to-end before committing real compute. Run on the `gpu-test` partition with 4 GPUs, half batch size, and a handful of iterations. We don't care about results — just that training launches, checkpoints save, and downstream stages load them correctly.

#### 8.1.1 `test_pretrain.sbatch` — Dense baseline

```bash
#!/bin/bash
#SBATCH --job-name=test-pretrain
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_pretrain_%j.out
#SBATCH --error=logs/test_pretrain_%j.err
set -e

cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

torchrun --standalone --nproc_per_node=4 \
    -m scripts.base_train -- \
    --depth=12 \
    --run="test-dense-pretrain" \
    --model-tag="test-dense" \
    --device-batch-size=32 \
    --max-steps=50

echo "=== test_pretrain PASSED ==="
```

#### 8.1.2 `test_pretrain_w_moe.sbatch` — MoE (no recurrence)

```bash
#!/bin/bash
#SBATCH --job-name=test-pretrain-moe
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_pretrain_moe_%j.out
#SBATCH --error=logs/test_pretrain_moe_%j.err
set -e

cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

torchrun --standalone --nproc_per_node=4 \
    -m scripts.base_train -- \
    --depth=12 \
    --run="test-moe-pretrain" \
    --model-tag="test-moe" \
    --device-batch-size=32 \
    --max-steps=50 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01

echo "=== test_pretrain_w_moe PASSED ==="
```

#### 8.1.3 `test_pretrain_w_moe_w_loop.sbatch` — MoE + fixed recurrence + ACT

```bash
#!/bin/bash
#SBATCH --job-name=test-pretrain-loop
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_pretrain_loop_%j.out
#SBATCH --error=logs/test_pretrain_loop_%j.err
set -e

cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Test fixed recurrence (N=4)
torchrun --standalone --nproc_per_node=4 \
    -m scripts.base_train -- \
    --depth=12 \
    --run="test-loop-fixed4" \
    --model-tag="test-loop-fixed4" \
    --device-batch-size=32 \
    --max-steps=50 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4 \
    --use-act=false

echo "--- Fixed recurrence OK ---"

# Test ACT (max_steps=4)
torchrun --standalone --nproc_per_node=4 \
    -m scripts.base_train -- \
    --depth=12 \
    --run="test-loop-act4" \
    --model-tag="test-loop-act4" \
    --device-batch-size=32 \
    --max-steps=50 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4 \
    --use-act=true

echo "=== test_pretrain_w_moe_w_loop PASSED ==="
```

#### 8.1.4 `test_sft.sbatch` — Dense SFT

```bash
#!/bin/bash
#SBATCH --job-name=test-sft
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_sft_%j.out
#SBATCH --error=logs/test_sft_%j.err
set -e

cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --run="test-dense-sft" \
    --model-tag="test-dense" \
    --device-batch-size=32 \
    --max-steps=50

echo "=== test_sft PASSED ==="
```

#### 8.1.5 `test_sft_w_moe.sbatch` — MoE SFT (no recurrence)

```bash
#!/bin/bash
#SBATCH --job-name=test-sft-moe
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_sft_moe_%j.out
#SBATCH --error=logs/test_sft_moe_%j.err
set -e

cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --run="test-moe-sft" \
    --model-tag="test-moe" \
    --device-batch-size=32 \
    --max-steps=50 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01

echo "=== test_sft_w_moe PASSED ==="
```

#### 8.1.6 `test_sft_w_moe_w_loop.sbatch` — MoE SFT + recurrence + ACT

```bash
#!/bin/bash
#SBATCH --job-name=test-sft-loop
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu-test
#SBATCH --output=logs/test_sft_loop_%j.out
#SBATCH --error=logs/test_sft_loop_%j.err
set -e

cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Test fixed recurrence SFT (loads from test-moe pretrained checkpoint)
torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --run="test-loop-fixed4-sft" \
    --model-tag="test-loop-fixed4" \
    --device-batch-size=32 \
    --max-steps=50 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4 \
    --use-act=false

echo "--- Fixed recurrence SFT OK ---"

# Test ACT SFT
torchrun --standalone --nproc_per_node=4 \
    -m scripts.chat_sft -- \
    --run="test-loop-act4-sft" \
    --model-tag="test-loop-act4" \
    --device-batch-size=32 \
    --max-steps=50 \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=0.01 \
    --max-recurrence-steps=4 \
    --use-act=true

echo "=== test_sft_w_moe_w_loop PASSED ==="
```

#### 8.1.7 `test_dependencies.sh` — Full pipeline: pretrain → SFT checkpoint handoff

This is the critical test: verifies that pretrain saves a checkpoint, SFT loads it, and the whole chain works. Uses SLURM dependency chains just like the real pipeline.

```bash
#!/bin/bash
# test_dependencies.sh — Smoke test the full pretrain → SFT pipeline
# Tests 3 paths: dense, MoE, MoE+loop. Each pretrain → SFT with dependency.
set -e

echo "=== Launching test dependency chain ==="
echo "Partition: gpu-test | GPUs: 4 | Max steps: 50 | d=12"
echo ""

# ---------- Path 1: Dense ----------
DENSE_PT=$(sbatch --parsable slurm/test_pretrain.sbatch)
echo "[dense] pretrain submitted: $DENSE_PT"

DENSE_SFT=$(sbatch --parsable --dependency=afterok:${DENSE_PT} slurm/test_sft.sbatch)
echo "[dense] sft submitted (depends on $DENSE_PT): $DENSE_SFT"

# ---------- Path 2: MoE (no loop) ----------
MOE_PT=$(sbatch --parsable slurm/test_pretrain_w_moe.sbatch)
echo "[moe] pretrain submitted: $MOE_PT"

MOE_SFT=$(sbatch --parsable --dependency=afterok:${MOE_PT} slurm/test_sft_w_moe.sbatch)
echo "[moe] sft submitted (depends on $MOE_PT): $MOE_SFT"

# ---------- Path 3: MoE + loop ----------
LOOP_PT=$(sbatch --parsable slurm/test_pretrain_w_moe_w_loop.sbatch)
echo "[moe+loop] pretrain submitted: $LOOP_PT"

LOOP_SFT=$(sbatch --parsable --dependency=afterok:${LOOP_PT} slurm/test_sft_w_moe_w_loop.sbatch)
echo "[moe+loop] sft submitted (depends on $LOOP_PT): $LOOP_SFT"

echo ""
echo "=== All test jobs submitted ==="
echo "Monitor: watch squeue -u \$USER"
echo ""
echo "Expected chain:"
echo "  dense:    $DENSE_PT → $DENSE_SFT"
echo "  moe:      $MOE_PT → $MOE_SFT"
echo "  moe+loop: $LOOP_PT → $LOOP_SFT"
echo ""
echo "If all 6 jobs complete without error, the pipeline is functional."
echo "Check logs/test_*.out for '=== ... PASSED ===' markers."
```

### 8.2 Base Pretraining Job

```bash
#!/bin/bash
#SBATCH --job-name=nanochat-pretrain
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --gres=gpu:8
#SBATCH --partition=pli
#SBATCH --account=llm_explore
#SBATCH --output=logs/pretrain_%j.out
#SBATCH --error=logs/pretrain_%j.err
set -e

# ===== Environment (PLI nodes have no internet) =====
cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# ===== Arguments (override via sbatch --export) =====
DEPTH=${DEPTH:-12}
RUN_NAME=${RUN_NAME:-"pretrain-d${DEPTH}"}
USE_MOE=${USE_MOE:-"false"}
MOE_NUM_EXPERTS=${MOE_NUM_EXPERTS:-64}
MOE_TOP_K=${MOE_TOP_K:-8}
MOE_INTERMEDIATE=${MOE_INTERMEDIATE:-256}
AUX_LOSS_COEFF=${AUX_LOSS_COEFF:-0.01}
MAX_RECURRENCE=${MAX_RECURRENCE:-1}
USE_ACT=${USE_ACT:-"false"}
MODEL_TAG=${MODEL_TAG:-"base"}

# ===== Build MOE flags =====
MOE_FLAGS=""
if [ "$USE_MOE" = "true" ]; then
    MOE_FLAGS="--use-moe \
        --moe-num-experts=${MOE_NUM_EXPERTS} \
        --moe-top-k=${MOE_TOP_K} \
        --moe-intermediate=${MOE_INTERMEDIATE} \
        --aux-loss-coeff=${AUX_LOSS_COEFF} \
        --max-recurrence-steps=${MAX_RECURRENCE} \
        --use-act=${USE_ACT}"
fi

# ===== Launch =====
torchrun --standalone --nproc_per_node=8 \
    -m scripts.base_train -- \
    --depth=${DEPTH} \
    --run="${RUN_NAME}" \
    --model-tag="${MODEL_TAG}" \
    ${MOE_FLAGS}

echo "Pretrain job ${RUN_NAME} completed at $(date)"
echo "Model tag: ${MODEL_TAG}"
```

### 8.3 SFT Job

```bash
#!/bin/bash
#SBATCH --job-name=nanochat-sft
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --gres=gpu:8
#SBATCH --partition=pli
#SBATCH --account=llm_explore
#SBATCH --output=logs/sft_%j.out
#SBATCH --error=logs/sft_%j.err
set -e

# ===== Environment (PLI nodes have no internet) =====
cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# ===== Arguments =====
RUN_NAME=${RUN_NAME:-"sft"}
MODEL_TAG=${MODEL_TAG:-"base"}
USE_MOE=${USE_MOE:-"false"}
# ... same MOE flags as pretrain ...

MOE_FLAGS=""
if [ "$USE_MOE" = "true" ]; then
    MOE_FLAGS="--use-moe \
        --moe-num-experts=${MOE_NUM_EXPERTS} \
        --moe-top-k=${MOE_TOP_K} \
        --moe-intermediate=${MOE_INTERMEDIATE} \
        --aux-loss-coeff=${AUX_LOSS_COEFF} \
        --max-recurrence-steps=${MAX_RECURRENCE} \
        --use-act=${USE_ACT}"
fi

# ===== SFT =====
torchrun --standalone --nproc_per_node=8 \
    -m scripts.chat_sft -- \
    --run="${RUN_NAME}" \
    --model-tag="${MODEL_TAG}" \
    ${MOE_FLAGS}

# ===== Eval =====
torchrun --standalone --nproc_per_node=8 \
    -m scripts.chat_eval -- -i sft

echo "SFT job ${RUN_NAME} completed at $(date)"
```

### 8.4 Pipeline with SLURM Dependencies

```bash
#!/bin/bash
# pipeline.sh — Launch pretrain → SFT as dependent SLURM jobs

set -e

# ===== Task 1: Dense Baseline =====
DENSE_PRETRAIN=$(sbatch --parsable --export=ALL,\
DEPTH=12,\
RUN_NAME=dense-baseline,\
USE_MOE=false,\
MODEL_TAG=dense \
    slurm/pretrain.sbatch)
echo "Submitted dense pretrain: $DENSE_PRETRAIN"

DENSE_SFT=$(sbatch --parsable --dependency=afterok:${DENSE_PRETRAIN} --export=ALL,\
RUN_NAME=dense-sft,\
MODEL_TAG=dense,\
USE_MOE=false \
    slurm/sft.sbatch)
echo "Submitted dense SFT (depends on $DENSE_PRETRAIN): $DENSE_SFT"

# ===== Task 1: MoE Aux Loss Sweep =====
for AUX in 0.001 0.01 0.1; do
    AUX_TAG=$(echo $AUX | tr '.' 'p')
    MOE_PRETRAIN=$(sbatch --parsable --export=ALL,\
DEPTH=12,\
RUN_NAME="moe-aux${AUX_TAG}",\
USE_MOE=true,\
MOE_NUM_EXPERTS=64,\
MOE_TOP_K=8,\
MOE_INTERMEDIATE=256,\
AUX_LOSS_COEFF=${AUX},\
MODEL_TAG="moe-aux${AUX_TAG}" \
        slurm/pretrain.sbatch)
    echo "Submitted moe-aux${AUX_TAG} pretrain: $MOE_PRETRAIN"

    MOE_SFT=$(sbatch --parsable --dependency=afterok:${MOE_PRETRAIN} --export=ALL,\
RUN_NAME="moe-sft-aux${AUX_TAG}",\
MODEL_TAG="moe-aux${AUX_TAG}",\
USE_MOE=true,\
MOE_NUM_EXPERTS=64,\
MOE_TOP_K=8,\
MOE_INTERMEDIATE=256,\
AUX_LOSS_COEFF=${AUX} \
        slurm/sft.sbatch)
    echo "Submitted moe SFT (depends on $MOE_PRETRAIN): $MOE_SFT"
done

# ===== Task 2: Looped-MoE (uses best aux coeff — set BEST_AUX manually after Task 1) =====
BEST_AUX=${BEST_AUX:-0.01}

for STEPS in 2 4 8; do
    LOOP_PRETRAIN=$(sbatch --parsable --export=ALL,\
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
        slurm/pretrain.sbatch)
    echo "Submitted loop-fixed-${STEPS} pretrain: $LOOP_PRETRAIN"

    LOOP_SFT=$(sbatch --parsable --dependency=afterok:${LOOP_PRETRAIN} --export=ALL,\
RUN_NAME="loop-fixed-${STEPS}-sft",\
MODEL_TAG="loop-fixed-${STEPS}",\
USE_MOE=true,\
MAX_RECURRENCE=${STEPS},\
AUX_LOSS_COEFF=${BEST_AUX} \
        slurm/sft.sbatch)
    echo "Submitted loop-fixed-${STEPS} SFT: $LOOP_SFT"
done

# ACT run
ACT_PRETRAIN=$(sbatch --parsable --export=ALL,\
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
    slurm/pretrain.sbatch)
echo "Submitted ACT pretrain: $ACT_PRETRAIN"

ACT_SFT=$(sbatch --parsable --dependency=afterok:${ACT_PRETRAIN} --export=ALL,\
RUN_NAME="loop-act-8-sft",\
MODEL_TAG="loop-act-8",\
USE_MOE=true,\
MAX_RECURRENCE=8,\
USE_ACT=true,\
AUX_LOSS_COEFF=${BEST_AUX} \
    slurm/sft.sbatch)
echo "Submitted ACT SFT: $ACT_SFT"

# ===== Task 2b: SFT-only ACT (pretrain base MoE, ACT only at SFT) =====
SFT_ONLY_ACT=$(sbatch --parsable --dependency=afterok:${MOE_PRETRAIN} --export=ALL,\
RUN_NAME="sft-only-act-8",\
MODEL_TAG="moe-aux$(echo ${BEST_AUX} | tr '.' 'p')",\
USE_MOE=true,\
MAX_RECURRENCE=8,\
USE_ACT=true,\
AUX_LOSS_COEFF=${BEST_AUX} \
    slurm/sft.sbatch)
echo "Submitted SFT-only ACT: $SFT_ONLY_ACT"

echo ""
echo "=== All jobs submitted. ==="
echo "Monitor with: watch squeue -u \$USER"
echo "Logs in: logs/"
```

### 8.5 Array Job for Sweeps

```bash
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

set -e

AUX_COEFFS=(0.001 0.01 0.1)
AUX=${AUX_COEFFS[$SLURM_ARRAY_TASK_ID]}
AUX_TAG=$(echo $AUX | tr '.' 'p')

# ===== Environment (PLI nodes have no internet) =====
cd /path/to/nanochat-looped-moe
source .venv/bin/activate
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

torchrun --standalone --nproc_per_node=8 \
    -m scripts.base_train -- \
    --depth=12 \
    --run="moe-sweep-aux${AUX_TAG}" \
    --model-tag="moe-aux${AUX_TAG}" \
    --use-moe \
    --moe-num-experts=64 \
    --moe-top-k=8 \
    --moe-intermediate=256 \
    --aux-loss-coeff=${AUX}
```

---

## 9. Results Template

### 9.1 Task 1 Results: Dense vs MoE

**Phase 1 (d=12, test):**

| Run | val_bpb ↓ | CORE ↑ | ARC-E ↑ | ARC-C ↑ | MMLU ↑ | GSM8K ↑ | HumanEval ↑ | ChatCORE ↑ |
|-----|:---------:|:------:|:-------:|:-------:|:------:|:-------:|:-----------:|:----------:|
| `dense-baseline` | | | | | | | | |
| `moe-aux0.001` | | | | | | | | |
| `moe-aux0.01` | | | | | | | | |
| `moe-aux0.1` | | | | | | | | |

**Phase 2 (d=20, main):**

| Run | val_bpb ↓ | CORE ↑ | ARC-E ↑ | ARC-C ↑ | MMLU ↑ | GSM8K ↑ | HumanEval ↑ | ChatCORE ↑ |
|-----|:---------:|:------:|:-------:|:-------:|:------:|:-------:|:-----------:|:----------:|
| `main-dense-baseline` | | | | | | | | |
| `main-moe-best` | | | | | | | | |

### 9.2 Task 2 Results: Looped-MoE

**Phase 1 (d=12, test):**

| Run | val_bpb ↓ | CORE ↑ | ChatCORE ↑ | avg_steps | Wall Time |
|-----|:---------:|:------:|:----------:|:---------:|:---------:|
| `moe-best` (no loop) | | | | 1.0 | |
| `loop-fixed-2` | | | | 2.0 | |
| `loop-fixed-4` | | | | 4.0 | |
| `loop-fixed-8` | | | | 8.0 | |
| `loop-act-8` | | | | ? | |
| `sft-only-act-8` | | | | ? | |

**Phase 2 (d=20, main) — winning configs only:**

| Run | val_bpb ↓ | CORE ↑ | ChatCORE ↑ | avg_steps | Wall Time |
|-----|:---------:|:------:|:----------:|:---------:|:---------:|
| `main-dense-baseline` | | | | — | |
| `main-moe-best` | | | | 1.0 | |
| `main-loop-best` | | | | ? | |

### 9.3 Task 3 Results: Advanced Formulations

| Run | ChatCORE ↑ | avg_steps | Notes |
|-----|:----------:|:---------:|-------|
| `sft-act-attn-std` | | | Standard inter-recurrence attn |
| `sft-act-attn-swa` | | | SWA inter-recurrence attn |
| `sft-act-stochastic` | | | Stochastic expert sampling |

---

## 10. Risks & Mitigations

| Risk | Likelihood | Mitigation |
|------|:----------:|------------|
| SonicMoE incompatible with `torch.compile` | Medium | Wrap sonic-moe forward in `@torch.compiler.disable`. Benchmark impact. |
| ACT doesn't learn to use >1 step (bias too strong) | Medium | Reduce halt bias from 5.0 to 3.0. Anneal bias during training. |
| Fixed recurrence N=8 makes training ~8× slower per MoE block | Certain | Budget for longer wall-clock. At N=8 MoE recurrence, per-token FLOPs match dense MLP, so 8× recurrence on MoE ≈ 1× dense MLP wall clock per layer. |
| aux_loss coefficient search space insufficient | Low | Extend sweep to {0.0001, 0.001, 0.005, 0.01, 0.05, 0.1} if results are noisy. |
| Muon optimizer unstable with MoE router weights | Medium | Route router params to AdamW (already planned). Monitor gradient norms on router. |
| MoE model uses 8× more memory than dense (more total params) | Medium | Use activation checkpointing. SonicMoE's memory-efficient backward helps (45% reduction). May need to reduce device_batch_size. |

---

## 11. Timeline

| Phase | Duration | Description |
|-------|:--------:|-------------|
| **Week 1** | 3 days | Fork nanochat, integrate sonic-moe, implement `MoEMLP`, `ACT`, modify `Block`/`GPT` |
| **Week 1** | 0.5 day | **Smoke tests**: Run `test_dependencies.sh` on `gpu-test` — validate dense/MoE/loop pretrain→SFT pipeline |
| **Week 1** | 1.5 days | Phase 1: Run Task 1 d=12 experiments (dense baseline + 3 MoE aux coeff runs) |
| **Week 2** | 3 days | Phase 1: Run Task 2 d=12 experiments (fixed recurrence 2/4/8 + ACT + SFT-only) |
| **Week 2** | 2 days | Phase 1: Analysis, pick winning configs for Phase 2 |
| **Week 3** | 3 days | Phase 2: Run winning configs at d=20 (dense + MoE + best looped-MoE). Implement Task 3 in parallel. |
| **Week 3** | 2 days | Phase 1: Run Task 3 d=12 experiments (inter-recurrence attn, stochastic sampling) |
| **Week 4** | 3 days | Phase 2: Run Task 3 winners at d=20. Final analysis. |
| **Week 4** | 2 days | Write-up, ablations, figures |

Total: ~4 weeks of focused work.

**Estimated compute cost:**
- Phase 1 (d=12): ~15 runs × ~6 min × $0.40/run ≈ **$6** (negligible)
- Phase 2 (d=20): ~5 runs × ~3 hrs × $72/run ≈ **$360**
- Total: **~$370** on 8×H100 at $24/hr

---

## Appendix A: Optimizer Assignment for MoE Parameters

Following nanochat's convention:

| Parameter Group | Optimizer | Notes |
|----------------|-----------|-------|
| MoE expert weights (`moe.experts.*`) | Muon | These are standard weight matrices |
| MoE router weights (`moe.router.*`) | AdamW | Router is a small linear layer, not a standard weight matrix |
| Halt head weights (`halt_head.*`) | AdamW | Small linear head |
| Embedding / Unembedding | AdamW | Same as nanochat default |
| Step embeddings | Frozen | Non-learnable sinusoidal |

## Appendix B: FLOPs Accounting for Looped-MoE

With our iso-active-FLOPs design, a single MoE pass costs the same as dense. Recurrence multiplies this.

**At d=12 (n_embd=768, expert_intermediate=256):**

```
Dense MLP FLOPs/token/layer (forward):
  = 2 × n_embd × (4 × n_embd)
  = 2 × 768 × 3072 = 4,718,592

MoE FLOPs/token/layer (no recurrence, forward):
  = top_k × 3 × n_embd × expert_intermediate
  = 8 × 3 × 768 × 256 = 4,718,592  ← matches dense by construction

MoE FLOPs/token/layer (N recurrence steps, forward):
  = N × 4,718,592
```

**FLOPs multiplier table:**

| Recurrence N | MoE FLOPs / Dense FLOPs | Interpretation |
|:------------:|:-----------------------:|---------------|
| 1 | 1.0× | Iso-FLOPs baseline (standard MoE) |
| 2 | 2.0× | 2× dense compute per MoE layer |
| 4 | 4.0× | 4× dense compute per MoE layer |
| 8 | 8.0× | 8× dense compute per MoE layer |

**Key insight**: Unlike the earlier iso-total-params design (where MoE was 16× cheaper per pass and could loop 16× for free), with iso-active-FLOPs each recurrence step costs real compute. **The hypothesis being tested is whether N recurrences through the MoE are more valuable than the equivalent compute spent on N× more transformer layers** — because the MoE can select *different experts* each recurrence, adaptively deepening specific knowledge pathways per token.

**For d=20 (n_embd=1280, expert_intermediate=448):**

```
Dense MLP FLOPs/token/layer (forward):
  = 2 × 1280 × 5120 = 13,107,200

MoE FLOPs/token/layer (forward):
  = 8 × 3 × 1280 × 448 = 13,762,560  (~5% overshoot due to alignment rounding)
```

The alignment rounding at d=20 introduces a small (~5%) FLOPs overshoot. This is negligible for training but should be noted in the results.

## Appendix C: SonicMoE API Quick Reference

```python
from sonicmoe import MoE, KernelBackendMoE
from sonicmoe.enums import ActivationType

# Construction
moe = MoE(
    num_experts=128,              # E: total experts
    num_experts_per_tok=8,        # K: top-k per token
    hidden_size=768,              # d: model dimension
    intermediate_size=16,         # n: expert FFN intermediate dim
    activation_function=ActivationType.SWIGLU,  # or RELU, GELU
    add_bias=False,
    std=0.02,                     # weight init std
).to(device="cuda", dtype=torch.bfloat16)

# Forward
output, aux_loss = moe(
    x,                            # [num_tokens, hidden_size] — 2D, flattened
    kernel_backend_moe=KernelBackendMoE.sonicmoe  # or .torch for fallback
)
# output: [num_tokens, hidden_size]
# aux_loss: scalar, load-balancing auxiliary loss

# Requirements: Hopper GPU, CUDA 12.9+, PyTorch 2.7+, Python 3.12+
```