"""
Mixture-of-Experts (MoE) modules for nanochat's Looped-MoE architecture.

Provides:
- MoEMLP: Drop-in replacement for nanochat's dense MLP, wrapping SonicMoE (or a
  pure-PyTorch fallback). Supports fixed recurrence and Adaptive Computation Time (ACT).
- RecurrenceAttention: Lightweight inter-recurrence attention for information
  diffusion between MoE loop iterations.

Design:
- Iso-active-FLOPs: expert_intermediate = n_embd / 3 (aligned to 64), so per-token
  active FLOPs match the dense MLP. Total params are ~8x larger.
- 64 routed experts, top-8 per token, SwiGLU activation.
- ACT uses a halt head + fixed sinusoidal step embeddings.

References:
- SonicMoE: https://github.com/Dao-AILab/sonic-moe
- Looped-MoE research plan (see project README)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Try to import SonicMoE; fall back to a pure-PyTorch implementation if unavailable.
try:
    from sonicmoe import MoE as SonicMoE, KernelBackendMoE
    from sonicmoe.enums import ActivationType
    HAS_SONICMOE = True
except ImportError:
    HAS_SONICMOE = False


# ---------------------------------------------------------------------------
# Helper: derive MoE config from nanochat depth
# ---------------------------------------------------------------------------

def get_moe_config(depth: int, num_experts: int = 64, top_k: int = 8) -> dict:
    """
    Derive MoE configuration from nanochat depth parameter.
    Maintains iso-active-FLOPs with dense MLP.

    Rule: expert_intermediate = n_embd / 3, aligned to nearest multiple of 64.
    Fixed: 64 routed experts, top-8 per token, SwiGLU activation.
    """
    n_embd = depth * 64
    expert_intermediate_exact = n_embd / 3
    expert_intermediate = round(expert_intermediate_exact / 64) * 64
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


# ---------------------------------------------------------------------------
# Pure-PyTorch MoE fallback (used when SonicMoE is not installed)
# ---------------------------------------------------------------------------

class _ExpertSwiGLU(nn.Module):
    """Single SwiGLU expert: gate + up → down."""
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TorchMoE(nn.Module):
    """
    Pure-PyTorch MoE layer. Functionally equivalent to SonicMoE but without
    fused kernels — useful for development, CPU testing, and non-Hopper GPUs.
    """
    def __init__(self, num_experts: int, num_experts_per_tok: int,
                 hidden_size: int, intermediate_size: int, std: float = 0.02):
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.hidden_size = hidden_size
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList([
            _ExpertSwiGLU(hidden_size, intermediate_size) for _ in range(num_experts)
        ])

    def forward(self, x):
        """
        Args:
            x: [num_tokens, hidden_size]
        Returns:
            output: [num_tokens, hidden_size]
            aux_loss: scalar load-balancing loss
        """
        num_tokens = x.shape[0]
        router_logits = self.router(x)  # [N, E]
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-K selection
        topk_weights, topk_indices = torch.topk(router_probs, self.num_experts_per_tok, dim=-1)  # [N, K]
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)  # renormalize

        # Compute expert outputs (loop-based, not efficient but correct)
        output = torch.zeros_like(x)
        for k in range(self.num_experts_per_tok):
            expert_indices = topk_indices[:, k]  # [N]
            weights = topk_weights[:, k].unsqueeze(-1)  # [N, 1]
            for e in range(self.num_experts):
                mask = (expert_indices == e)
                if mask.any():
                    expert_input = x[mask]
                    expert_output = self.experts[e](expert_input)
                    output[mask] += weights[mask] * expert_output

        # Auxiliary load-balancing loss (Switch Transformer style)
        # fraction of tokens routed to each expert
        tokens_per_expert = torch.zeros(self.num_experts, device=x.device)
        for k in range(self.num_experts_per_tok):
            one_hot = F.one_hot(topk_indices[:, k], self.num_experts).float()
            tokens_per_expert += one_hot.sum(dim=0)
        tokens_per_expert = tokens_per_expert / (num_tokens * self.num_experts_per_tok)
        # average router probability per expert
        avg_prob = router_probs.mean(dim=0)
        # aux loss = E * sum(f_i * p_i)
        aux_loss = self.num_experts * (tokens_per_expert * avg_prob).sum()

        return output, aux_loss


# ---------------------------------------------------------------------------
# MoEMLP: drop-in replacement for nanochat's dense MLP
# ---------------------------------------------------------------------------

class MoEMLP(nn.Module):
    """
    Drop-in replacement for the dense MLP in nanochat's GPT Block.
    Wraps SonicMoE (or TorchMoE fallback) and adds Looped-MoE / ACT support.
    """
    def __init__(
        self,
        hidden_size: int,
        num_experts: int = 64,
        num_experts_per_tok: int = 8,
        expert_intermediate: int | None = None,
        max_recurrence_steps: int = 1,
        use_act: bool = False,
        aux_loss_coeff: float = 0.01,
        act_loss_coeff: float = 0.01,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.max_steps = max_recurrence_steps
        self.use_act = use_act
        self.aux_loss_coeff = aux_loss_coeff
        self.act_loss_coeff = act_loss_coeff

        # Auto-derive expert_intermediate if not provided
        if expert_intermediate is None:
            expert_intermediate = round((hidden_size / 3) / 64) * 64
            expert_intermediate = max(expert_intermediate, 64)
        self.expert_intermediate = expert_intermediate

        # Build the MoE layer
        if HAS_SONICMOE:
            self.moe = SonicMoE(
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                hidden_size=hidden_size,
                intermediate_size=expert_intermediate,
                activation_function=ActivationType.SWIGLU,
                add_bias=False,
                std=0.02,
            )
        else:
            self.moe = TorchMoE(
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                hidden_size=hidden_size,
                intermediate_size=expert_intermediate,
                std=0.02,
            )

        # ACT halting head + step embeddings (only if looping)
        if use_act or max_recurrence_steps > 1:
            self.halt_head = nn.Linear(hidden_size, 1)
            # Initialize to strongly favor halting on step 1
            nn.init.zeros_(self.halt_head.weight)
            nn.init.constant_(self.halt_head.bias, 5.0)  # sigmoid(5) ≈ 0.993

            # Fixed sinusoidal step embeddings (not learned)
            self.register_buffer(
                'step_embeds',
                self._make_step_embeddings(max_recurrence_steps, hidden_size),
            )

    @staticmethod
    def _make_step_embeddings(max_steps: int, dim: int) -> torch.Tensor:
        """Fixed sinusoidal embeddings for recurrence step index."""
        pe = torch.zeros(max_steps, dim)
        position = torch.arange(0, max_steps, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe  # [max_steps, dim]

    def _moe_forward(self, x):
        """Dispatch to SonicMoE or TorchMoE.
        Wrapped with torch.compiler.disable for SonicMoE since its custom CUDA
        kernels (CuTeDSL/Triton) may not be compatible with torch.compile."""
        if HAS_SONICMOE:
            return self._sonic_forward(x)
        else:
            return self.moe(x)

    @torch.compiler.disable
    def _sonic_forward(self, x):
        return self.moe(x, kernel_backend_moe=KernelBackendMoE.sonicmoe)

    def forward(self, x):
        """
        Args:
            x: [N, D] — flattened hidden states (batch*seq, hidden_size)
        Returns:
            output: [N, D]
            aux_loss: scalar, accumulated aux loss over all recurrence steps (scaled)
            act_loss: scalar, ponder cost (0 if not using ACT)
            avg_steps: float, mean number of recurrence steps taken
        """
        device = x.device

        # ── Fast path: no looping ──────────────────────────────────────
        if self.max_steps == 1:
            output, aux_loss = self._moe_forward(x)
            return output, aux_loss * self.aux_loss_coeff, torch.zeros(1, device=device), 1.0

        # ── Fixed recurrence (no ACT) ─────────────────────────────────
        if not self.use_act:
            total_aux_loss = torch.zeros(1, device=device)
            for step in range(self.max_steps):
                x_out, aux_loss = self._moe_forward(x)
                total_aux_loss = total_aux_loss + aux_loss
                x = x_out
            total_aux_loss = total_aux_loss / self.max_steps
            return x, total_aux_loss * self.aux_loss_coeff, torch.zeros(1, device=device), float(self.max_steps)

        # ── Adaptive Computation Time (ACT) ───────────────────────────
        total_aux_loss = torch.zeros(1, device=device)
        halting_prob = torch.zeros(x.shape[0], 1, device=device)
        n_updates = torch.zeros(x.shape[0], 1, device=device)
        output = torch.zeros_like(x)

        for step in range(self.max_steps):
            # Halting probability conditioned on step
            step_embed = self.step_embeds[step].unsqueeze(0).expand_as(x)
            h = torch.sigmoid(self.halt_head(x + step_embed))  # [N, 1]

            # MoE forward
            x_new, aux_loss = self._moe_forward(x)
            total_aux_loss = total_aux_loss + aux_loss

            # ACT logic
            still_running = (halting_prob < 1.0).float()

            # Determine which tokens halt at this step
            new_halted = (halting_prob + h >= 1.0).float() * still_running
            still_running_after = still_running * (1.0 - new_halted)

            # Weight for this step's contribution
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

        # Normalize aux_loss by actual steps taken
        total_aux_loss = total_aux_loss / max(step + 1, 1)
        avg_steps = n_updates.mean().item()

        return output, total_aux_loss * self.aux_loss_coeff, act_loss, avg_steps


# ---------------------------------------------------------------------------
# RecurrenceAttention: lightweight inter-recurrence attention
# ---------------------------------------------------------------------------

class RecurrenceAttention(nn.Module):
    """
    Lightweight causal attention for inter-recurrence information diffusion.
    Fixed dimension (num_heads * head_dim) regardless of model size, to keep
    overhead small relative to MoE compute.
    """
    def __init__(self, hidden_size: int, num_heads: int = 4, head_dim: int = 32):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim
        self.qkv = nn.Linear(hidden_size, 3 * inner_dim, bias=False)
        self.out_proj = nn.Linear(inner_dim, hidden_size, bias=False)

    def forward(self, x):
        """
        Args:
            x: [B, T, D]
        Returns:
            [B, T, D]
        """
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)  # each [B, T, H, head_dim]
        q = q.transpose(1, 2)    # [B, H, T, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, -1)
        return self.out_proj(out)
