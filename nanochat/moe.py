"""
Mixture-of-Experts (MoE) module for nanochat.

Provides:
- TorchMoE: pure-PyTorch MoE (works on any GPU / CPU). Expert-loop dispatch.
- MoEMLP: drop-in MLP replacement wrapping SonicMoE or TorchMoE, with
  fixed recurrence (looped-MoE) and Adaptive Computation Time (ACT).
- RecurrenceAttention: lightweight inter-recurrence causal attention (Task 3).
- get_moe_config(depth): derive iso-active-FLOPs expert_intermediate from depth.

Design:
  expert_intermediate = round(n_embd / 3 / 64) * 64   (iso-active-FLOPs with dense MLP)
  64 routed experts, top-8 per token, SwiGLU activation.
  Switch Transformer aux loss: E * sum(f_i * p_i).
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    HAS_LIGER = True
except ImportError:
    HAS_LIGER = False

# SonicMoE is a required dependency (always installed via third_party/sonic-moe).
# However, importing it triggers Hopper-only GPU checks (quack GEMM kernels),
# so we lazy-import only when the user selects backend="sonic" (the default).
# Backend selection is user-controlled via --moe-backend flag.
# On non-Hopper hardware, use --moe-backend=torch.


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------

def get_moe_config(depth: int, num_experts: int = 64, top_k: int = 8) -> dict:
    """
    Derive MoE configuration from nanochat depth parameter.
    Maintains iso-active-FLOPs with the dense MLP (4x expansion, ReLU²).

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
        'granularity_ludziejewski': round(4 * n_embd / expert_intermediate, 1),
        'granularity_tgl': round(2 * n_embd / expert_intermediate, 1),
        'total_moe_params_per_layer': num_experts * 3 * n_embd * expert_intermediate,
        'active_flops_per_token': top_k * 3 * n_embd * expert_intermediate,
        'dense_flops_per_token': 8 * n_embd ** 2,
        'flops_match_ratio': (top_k * 3 * n_embd * expert_intermediate) / (8 * n_embd ** 2),
    }


# ---------------------------------------------------------------------------
# TorchMoE — pure-PyTorch fallback (works on A100 / CPU / any GPU)
# ---------------------------------------------------------------------------

class _ExpertSwiGLU(nn.Module):
    """Single SwiGLU expert: gate_proj, up_proj, down_proj."""
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    @torch.compiler.disable
    def forward(self, x):
        # SwiGLU: silu(gate(x)) * up(x), then project back
        # @torch.compiler.disable: expert dispatch sends variable token counts,
        # so torch.compile just wastes time recompiling for each new shape.
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if HAS_LIGER:
            h = LigerSiLUMulFunction.apply(gate, up)
        else:
            h = F.silu(gate) * up
        return self.down_proj(h)


class TorchMoE(nn.Module):
    """
    Pure-PyTorch MoE with top-K routing and SwiGLU experts.

    Dispatch: loop over E experts, each iteration is vectorized over tokens
    assigned to that expert.  O(E) Python iterations, not O(K*E).

    Aux loss: Switch Transformer style — E * sum(f_i * p_i) where
      f_i = fraction of tokens routed to expert i,
      p_i = mean router probability for expert i.
    """

    def __init__(self, num_experts: int, num_experts_per_tok: int,
                 hidden_size: int, intermediate_size: int):
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # Router: linear projection to expert logits (no bias)
        self.router = nn.Linear(hidden_size, num_experts, bias=False)

        # E independent SwiGLU experts
        self.experts = nn.ModuleList([
            _ExpertSwiGLU(hidden_size, intermediate_size)
            for _ in range(num_experts)
        ])

    def forward(self, x):
        """
        Args:
            x: [N, D] — 2D flattened hidden states.
        Returns:
            output: [N, D]
            aux_loss: scalar (unscaled — caller multiplies by coeff)
        """
        N, D = x.shape

        # Router logits → softmax probabilities
        logits = self.router(x)                       # [N, E]
        probs = F.softmax(logits, dim=-1)             # [N, E]

        # Top-K selection
        topk_probs, topk_indices = torch.topk(probs, self.num_experts_per_tok, dim=-1)  # [N, K]
        # Renormalize top-K probabilities so they sum to 1
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)  # [N, K]

        # Dispatch: accumulate weighted expert outputs
        output = torch.zeros_like(x)  # [N, D]
        # Build a flat assignment: which (token, slot) pairs go to which expert
        # topk_indices is [N, K], flatten to [N*K]
        flat_indices = topk_indices.view(-1)           # [N*K]
        flat_probs = topk_probs.view(-1)               # [N*K]
        # token index for each entry in flat arrays
        token_ids = torch.arange(N, device=x.device).unsqueeze(1).expand(N, self.num_experts_per_tok).reshape(-1)  # [N*K]

        for e_idx in range(self.num_experts):
            # Mask: which entries in flat arrays are assigned to expert e_idx
            mask = (flat_indices == e_idx)
            if not mask.any():
                continue
            # Gather the tokens that go to this expert
            tok_sel = token_ids[mask]               # subset of token indices
            w_sel = flat_probs[mask].unsqueeze(-1)  # [n_sel, 1]
            expert_input = x[tok_sel]               # [n_sel, D]
            expert_output = self.experts[e_idx](expert_input)  # [n_sel, D]
            # Weighted scatter-add back (cast to output dtype for autocast compatibility)
            output.index_add_(0, tok_sel, (w_sel * expert_output).to(output.dtype))

        # Aux loss: Switch Transformer style  E * sum(f_i * p_i)
        # f_i: fraction of tokens dispatched to expert i
        # We count each top-K slot as one dispatch
        # one_hot: [N*K, E]
        one_hot = F.one_hot(flat_indices, self.num_experts).float()  # [N*K, E]
        f = one_hot.sum(0) / (N * self.num_experts_per_tok)         # [E] fraction
        p = probs.mean(0)                                            # [E] mean prob
        aux_loss = self.num_experts * (f * p).sum()

        return output, aux_loss


# ---------------------------------------------------------------------------
# MoEMLP — drop-in MLP replacement for nanochat Block
# ---------------------------------------------------------------------------

class MoEMLP(nn.Module):
    """
    Drop-in replacement for the dense MLP in nanochat's GPT Block.
    Wraps SonicMoE (Hopper) or TorchMoE (fallback) and adds:
      - Fixed recurrence (looped-MoE): loop N times through MoE
      - ACT (Adaptive Computation Time): per-token halting

    Forward contract:
        input:  x [N, D]  (2D, already flattened by Block)
        output: (output, aux_loss, act_loss, avg_steps)
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int = 64,
        num_experts_per_tok: int = 8,
        expert_intermediate: int = 0,   # 0 = auto-derive
        max_recurrence_steps: int = 1,  # 1 = no looping
        use_act: bool = False,
        aux_loss_coeff: float = 0.01,
        act_loss_coeff: float = 0.01,
        backend: str = "sonic",         # "sonic" (default) or "torch" (fallback)
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_steps = max_recurrence_steps
        self.use_act = use_act
        self.aux_loss_coeff = aux_loss_coeff
        self.act_loss_coeff = act_loss_coeff

        # Auto-derive expert_intermediate if not provided (iso-active-FLOPs rule)
        if expert_intermediate <= 0:
            expert_intermediate = round((hidden_size / 3) / 64) * 64
            expert_intermediate = max(expert_intermediate, 64)
        self.expert_intermediate = expert_intermediate
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok

        # Backend selection: user-controlled via --moe-backend flag
        assert backend in ("sonic", "torch"), f"Unknown MoE backend: {backend!r}. Use 'sonic' or 'torch'."
        self._use_sonic = (backend == "sonic")
        if self._use_sonic:
            # Lazy-import: sonicmoe is always installed, but importing it
            # triggers Hopper-only GPU checks. Fail fast with a clear message.
            from sonicmoe import MoE as SonicMoE
            from sonicmoe.enums import ActivationType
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
            )

        # Halt head + step embeddings — always created so the state_dict is
        # consistent regardless of recurrence config (no mismatch at SFT load).
        self.halt_head = nn.Linear(hidden_size, 1)
        # Bias=5.0 → sigmoid(5)≈0.993, strongly favors halting at step 1
        nn.init.zeros_(self.halt_head.weight)
        nn.init.constant_(self.halt_head.bias, 5.0)
        # Freeze halt_head when not using ACT (avoids None grads in optimizer)
        if not use_act:
            self.halt_head.weight.requires_grad_(False)
            self.halt_head.bias.requires_grad_(False)
        # Fixed sinusoidal step embeddings (not learned)
        max_steps_for_embed = max(max_recurrence_steps, 2)  # always at least 2 steps worth
        self.register_buffer(
            'step_embeds',
            self._make_step_embeddings(max_steps_for_embed, hidden_size),
        )

    @staticmethod
    def _make_step_embeddings(max_steps: int, dim: int) -> torch.Tensor:
        """Fixed sinusoidal embeddings for recurrence step index."""
        pe = torch.zeros(max_steps, dim)
        position = torch.arange(0, max_steps, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:dim // 2] if dim % 2 else div_term)
        return pe  # [max_steps, dim]

    def _moe_forward(self, x):
        """Call the underlying MoE, wrapping SonicMoE with torch.compiler.disable."""
        if self._use_sonic:
            return self._sonic_forward(x)
        return self.moe(x)

    @torch.compiler.disable
    def _sonic_forward(self, x):
        """SonicMoE forward — disabled for torch.compile (custom kernels)."""
        from sonicmoe import KernelBackendMoE
        return self.moe(x, kernel_backend_moe=KernelBackendMoE.sonicmoe)

    def forward(self, x):
        """
        Args:
            x: [N, D] — 2D flattened hidden states
        Returns:
            output:    [N, D]
            aux_loss:  scalar (scaled by aux_loss_coeff)
            act_loss:  scalar (scaled by act_loss_coeff, 0 if no ACT)
            avg_steps: float, mean recurrence steps taken
        """
        zero = torch.tensor(0.0, device=x.device, dtype=x.dtype)

        # Fast path: no looping (max_steps == 1)
        if self.max_steps == 1:
            output, aux_loss = self._moe_forward(x)
            return output, aux_loss * self.aux_loss_coeff, zero, 1.0

        # === Fixed recurrence (no ACT) ===
        if not self.use_act:
            total_aux_loss = zero
            for step in range(self.max_steps):
                x_step = x + self.step_embeds[step].unsqueeze(0)
                x, aux_loss = self._moe_forward(x_step)
                total_aux_loss = total_aux_loss + aux_loss
            total_aux_loss = total_aux_loss / self.max_steps
            return x, total_aux_loss * self.aux_loss_coeff, zero, float(self.max_steps)

        # === Adaptive Computation Time (ACT) ===
        N = x.shape[0]
        halting_prob = torch.zeros(N, 1, device=x.device, dtype=x.dtype)
        output = torch.zeros_like(x)
        n_updates = torch.zeros(N, 1, device=x.device, dtype=x.dtype)
        total_aux_loss = zero

        for step in range(self.max_steps):
            # Halting probability conditioned on step
            step_embed = self.step_embeds[step].unsqueeze(0)  # [1, D]
            h = torch.sigmoid(self.halt_head(x + step_embed))  # [N, 1]

            # MoE forward
            x_new, aux_loss = self._moe_forward(x + step_embed)
            total_aux_loss = total_aux_loss + aux_loss

            # Which tokens are still running?
            still_running = (halting_prob < 1.0).float()

            # Which tokens halt at this step?
            new_halted = (halting_prob + h >= 1.0).float() * still_running
            still_running_after = still_running * (1.0 - new_halted)

            # Weight: running tokens get h, newly halted get remainder
            weight = h * still_running_after + (1.0 - halting_prob) * new_halted

            # Accumulate weighted output
            output = output + weight * x_new
            halting_prob = halting_prob + h * still_running
            n_updates = n_updates + still_running

            # Update x for next iteration (only still-running tokens)
            x = torch.where(still_running.bool(), x_new, x)

            # Early exit if all tokens have halted
            if (still_running_after == 0).all():
                break

        # Ponder cost: penalize using more steps
        act_loss = n_updates.mean() * self.act_loss_coeff
        # Normalize aux_loss by actual steps used
        avg_steps = n_updates.mean().item()
        total_aux_loss = total_aux_loss / max(step + 1, 1)

        return output, total_aux_loss * self.aux_loss_coeff, act_loss, avg_steps

    @torch.no_grad()
    def init_weights(self, n_embd: int):
        """
        Initialize MoE weights after meta device materialization.
        Called from GPT.init_weights().

        Expert down_proj → zeros (like dense c_proj).
        Router → zeros (uniform routing at init).
        Gate/up_proj → uniform with same std as dense MLP.
        """
        s = 3**0.5 * n_embd**-0.5  # sqrt(3) * 1/sqrt(n_embd), same as dense MLP init

        if self._use_sonic:
            # SonicMoE manages its own parameter layout; skip manual init.
            # Cast to bf16: SonicMoE's custom CUDA kernels bypass autocast,
            # so weights must match the bf16 activations explicitly.
            self.moe.to(dtype=torch.bfloat16)
        else:
            # TorchMoE: init each expert
            for expert in self.moe.experts:
                torch.nn.init.uniform_(expert.gate_proj.weight, -s, s)
                torch.nn.init.uniform_(expert.up_proj.weight, -s, s)
                torch.nn.init.zeros_(expert.down_proj.weight)  # like c_proj
            # Router → kaiming_uniform (default nn.Linear init, matches modded-nanogpt-moe)
            torch.nn.init.kaiming_uniform_(self.moe.router.weight, a=math.sqrt(5))

        # Halt head (always present)
        torch.nn.init.zeros_(self.halt_head.weight)
        torch.nn.init.constant_(self.halt_head.bias, 5.0)


# ---------------------------------------------------------------------------
# RecurrenceAttention — lightweight inter-recurrence causal attention (Task 3)
# ---------------------------------------------------------------------------

class RecurrenceAttention(nn.Module):
    """
    Lightweight attention for inter-recurrence information diffusion.
    Fixed small dimension (4 heads x 32 dim = 128 inner) regardless of model size.
    """

    def __init__(self, hidden_size: int, num_heads: int = 4, head_dim: int = 32,
                 attn_type: str = 'standard', window_size: int = 512):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attn_type = attn_type
        self.window_size = window_size
        inner_dim = num_heads * head_dim

        self.qkv = nn.Linear(hidden_size, 3 * inner_dim, bias=False)
        self.out_proj = nn.Linear(inner_dim, hidden_size, bias=False)

    def forward(self, x):
        """
        Args:
            x: [B, T, D] — 3D hidden states (NOT flattened)
        Returns:
            output: [B, T, D]
        """
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)  # each [B, T, H, head_dim]
        q = q.transpose(1, 2)    # [B, H, T, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.attn_type == 'standard':
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.attn_type == 'swa':
            # Sliding window: create an additive mask
            mask = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
            # Zero out positions beyond window_size
            if self.window_size < T:
                mask = mask & torch.ones(T, T, device=x.device, dtype=torch.bool).triu(-(self.window_size - 1))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            raise ValueError(f"Unknown attn_type: {self.attn_type}")

        out = out.transpose(1, 2).reshape(B, T, -1)  # [B, T, inner_dim]
        return self.out_proj(out)
