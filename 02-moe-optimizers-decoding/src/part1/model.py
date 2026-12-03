"""
src/part1/model.py — Decoder-only Transformer with pluggable FFN (MLP or MoE).

The Transformer accepts a config and swaps
MLP <-> MoE transparently via config.use_moe and config.moe_variant.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TransformerConfig:
    # Core dimensions
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    n_ctx: int = 256
    d_ff: int = 2048
    vocab_size: int = 32000
    dropout: float = 0.1

    # FFN selection
    use_moe: bool = False
    # Variant: 1=MLP, 2=MoE-top1, 3=MoE-top2, 4=shared+routed, 5=same-active
    moe_variant: int = 1

    # MoE settings (set automatically based on variant)
    num_experts: int = 4
    top_k: int = 1
    num_shared_experts: int = 0   # for variant 4
    aux_loss_coef: float = 0.01   # Switch-style load-balancing loss weight (0 disables); MoE variants only

    def __post_init__(self):
        # Auto-configure MoE settings from variant number
        if self.moe_variant == 1:
            self.use_moe = False
        elif self.moe_variant == 2:
            self.use_moe = True
            self.num_experts = 4
            self.top_k = 1
            self.num_shared_experts = 0
        elif self.moe_variant == 3:
            self.use_moe = True
            self.num_experts = 4
            self.top_k = 2
            self.num_shared_experts = 0
        elif self.moe_variant == 4:
            self.use_moe = True
            self.num_experts = 4        # 1 shared + 3 routed
            self.top_k = 1              # top-1 of the 3 routed
            self.num_shared_experts = 1
        elif self.moe_variant == 5:
            # Same ACTIVE params as the dense MLP, with 4 experts / 2 active.
            # active_params = top_k * (2 * d_model * expert_d_ff) = 2 * d_model * d_ff  (MLP params)
            # => expert_d_ff = d_ff / top_k = d_ff / 2   -> total params = 2x the dense MLP.
            self.use_moe = True
            self.num_experts = 4
            self.top_k = 2
            self.num_shared_experts = 0
            # expert_d_ff = d_ff // top_k — set in MoE.__init__ using this d_ff


# ---------------------------------------------------------------------------
# Standard 2-layer MLP  (Variant 1)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Standard 2-layer feed-forward network."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, N_ctx, d_model)
            token_mask: ignored (only the MoE uses it); keeps the MLP/MoE call signature identical.
        Returns:
            (B, N_ctx, d_model)
        """
        return self.fc2(self.dropout(self.act(self.fc1(x))))


# ---------------------------------------------------------------------------
# Router / Gating Network
# ---------------------------------------------------------------------------

class Router(nn.Module):
    """
    Computes per-token routing probabilities over experts.

    This is the gating function — the core of any MoE layer.
    """

    def __init__(self, d_model: int, num_experts: int):
        super().__init__()
        # No bias — standard practice (Mixtral, DeepSeek)
        self.gate = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor, top_k: int = 1):
        """
        Args:
            x: (B, N_ctx, d_model)
            top_k: number of experts to select per token

        Returns:
            probs:            (B*N_ctx, num_experts)  full softmax distribution (for the balancing loss)
            router_weights:   (B*N_ctx, top_k)        gate value multiplied with each chosen expert's output
            selected_experts: (B*N_ctx, top_k)        indices of chosen experts
        """
        D = x.shape[-1]
        flat = x.reshape(-1, D)                        # (B*T, D)
        logits = self.gate(flat).float()               # (B*T, num_experts), fp32 for a stable softmax
        probs = F.softmax(logits, dim=-1)              # full distribution
        top_vals, top_idx = torch.topk(probs, top_k, dim=-1)  # (B*T, top_k)
        if top_k == 1:
            # Switch-Transformer style: gate = raw softmax probability of the chosen expert.
            # (Re-normalising a single weight gives exactly 1.0 -> no gradient reaches the router,
            #  i.e. the router would never learn.)
            router_weights = top_vals
        else:
            # Mixtral style: re-normalise over the chosen experts so the weights sum to 1.
            router_weights = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-9)
        return probs, router_weights, top_idx


# ---------------------------------------------------------------------------
# Single Expert FFN
# ---------------------------------------------------------------------------

class Expert(nn.Module):
    """A single expert: identical structure to MLP (including dropout, so only the routing differs)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.act(self.fc1(x))))


# ---------------------------------------------------------------------------
# MoE Layer  (Variants 2, 3, 4, 5)
# ---------------------------------------------------------------------------

class MoE(nn.Module):
    """
    Mixture-of-Experts feed-forward layer.

    Supports:
        - Variant 2: 4 experts, top-1
        - Variant 3: 4 experts, top-2
        - Variant 4: 1 shared expert (always active) + 3 routed, top-1 of routed
        - Variant 5: 4 experts, top-2, same active params as Variant 1

    Total-parameter constraint:
        Variants 1-4 must have the SAME total parameter count.
        Variant 5 must have the same ACTIVE parameter count as Variant 1.

    Concretely, for variants 2-4:
        total_params(MoE) == total_params(MLP)
        => num_experts * (2 * d_model * expert_d_ff) == 2 * d_model * d_ff
        => expert_d_ff = d_ff / num_experts
        (variant 4: the shared expert counts as one of the 4 experts)
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.top_k = config.top_k
        self.num_shared = config.num_shared_experts
        self.num_routed = config.num_experts - config.num_shared_experts
        self.d_model = config.d_model
        self.aux_loss_coef = config.aux_loss_coef
        self.track_usage = False        # switched on by Transformer.set_usage_tracking (heatmap analysis)
        self.aux_loss = None            # load-balancing loss of the last training forward

        # -------------------------------------------------------------------
        # Compute expert_d_ff to match parameter budget.
        #
        # MLP total params (2 matrices, ignoring biases) = 2 * d_model * d_ff
        #
        # Variants 2-4: SAME TOTAL params as MLP
        #   num_experts * 2 * d_model * expert_d_ff = 2 * d_model * d_ff
        #   => expert_d_ff = d_ff // num_experts
        #   (For variant 4: all 4 experts count in total param budget.)
        #
        # Variant 5: SAME ACTIVE params as MLP
        #   top_k * 2 * d_model * expert_d_ff = 2 * d_model * d_ff
        #   => expert_d_ff = d_ff // top_k
        # -------------------------------------------------------------------
        if config.moe_variant == 5:
            self.expert_d_ff = config.d_ff // max(config.top_k, 1)
        else:
            self.expert_d_ff = config.d_ff // max(config.num_experts, 1)

        # Shared expert(s) — always executed (variant 4)
        self.shared_experts = nn.ModuleList([
            Expert(config.d_model, self.expert_d_ff, config.dropout)
            for _ in range(self.num_shared)
        ])

        # Routed experts — selected by the router
        self.routed_experts = nn.ModuleList([
            Expert(config.d_model, self.expert_d_ff, config.dropout)
            for _ in range(self.num_routed)
        ])

        # Router only routes over the routed experts
        self.router = Router(config.d_model, self.num_routed)

        # For tracking expert usage (used in heatmap analysis)
        self.register_buffer(
            "expert_usage_counts",
            torch.zeros(self.num_routed, dtype=torch.long)
        )

    def forward(self, x: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, N_ctx, d_model)
            token_mask: optional (B, N_ctx) bool, True for real tokens / False for padding. Only used so
                        that padding does not pollute the usage statistics and the balancing loss.
        Returns:
            (B, N_ctx, d_model)
        """
        B, T, D = x.shape
        flat = x.reshape(-1, D)         # (N, D) where N = B*T
        N = flat.size(0)

        # ------------------------------------------------------------------
        # Step 1 — Route
        # ------------------------------------------------------------------
        probs, router_weights, selected_experts = self.router(x, top_k=self.top_k)
        # router_weights:   (N, top_k)
        # selected_experts: (N, top_k)  — expert indices in [0, num_routed)

        # ------------------------------------------------------------------
        # Step 2 & 3 — Expert-parallel dispatch + weighted combine
        # Group tokens by expert to avoid a Python-level token loop.
        # ------------------------------------------------------------------
        out = torch.zeros(N, D, device=x.device, dtype=x.dtype)

        for k in range(self.top_k):
            expert_ids = selected_experts[:, k]    # (N,)  which expert for slot k
            weights_k = router_weights[:, k]       # (N,)  its gate value

            for e_idx, expert in enumerate(self.routed_experts):
                # Which tokens pick expert e_idx at slot k?
                idx = (expert_ids == e_idx).nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                expert_out = expert(flat[idx])     # (n_e, D)
                contrib = weights_k[idx].unsqueeze(-1) * expert_out
                out.index_add_(0, idx, contrib.to(out.dtype))

        # ------------------------------------------------------------------
        # Step 4 — Shared experts (variant 4: always active for every token)
        # ------------------------------------------------------------------
        for shared_expert in self.shared_experts:
            out = out + shared_expert(flat)

        # ------------------------------------------------------------------
        # Step 5 — Usage statistics + load-balancing loss
        # ------------------------------------------------------------------
        valid = token_mask.reshape(-1) if token_mask is not None else None
        if self.track_usage:
            with torch.no_grad():
                sel = selected_experts if valid is None else selected_experts[valid]
                self.expert_usage_counts += torch.bincount(sel.reshape(-1), minlength=self.num_routed)
        if self.training and self.aux_loss_coef > 0:
            # Switch-Transformer loss  E * sum_i f_i * P_i  (f_i: fraction of routing slots sent to expert i,
            # P_i: mean router probability of expert i). Equals 1 when the load is perfectly uniform.
            w = valid.float() if valid is not None else torch.ones(N, device=x.device)
            denom = w.sum().clamp(min=1.0)
            onehot = F.one_hot(selected_experts, self.num_routed).sum(dim=1).float()   # (N, E)
            f = (onehot * w.unsqueeze(-1)).sum(0) / (denom * self.top_k)
            P = (probs * w.unsqueeze(-1)).sum(0) / denom
            self.aux_loss = self.num_routed * (f.detach() * P).sum()
        else:
            self.aux_loss = None

        return out.view(B, T, D)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.
    Uses torch.nn.functional.scaled_dot_product_attention.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        self.d_model = config.d_model

        # Q, K, V projection (combined for efficiency)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x)  # (B, T, 3*D)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape to (B, n_heads, T, d_head)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # Flash-attention (causal mask built-in). Right-padding needs no extra mask: with a causal mask a
        # real token can never attend to the pad tokens that come after it.
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout.p if self.training else 0.0, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        # Drop-in MoE or MLP based on config
        self.ffn = MoE(config) if config.use_moe else MLP(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ffn(self.ln2(x), token_mask))
        return x


# ---------------------------------------------------------------------------
# Full Decoder-only Transformer
# ---------------------------------------------------------------------------

class Transformer(nn.Module):

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.n_ctx, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying (standard practice)
        self.lm_head.weight = self.token_emb.weight

        # Init weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        gather_positions: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            input_ids: (B, T)  token indices
            targets:   (B, T)  next-token labels, -100 = ignored
            gather_positions: (B,) optional. If given only the logits at these positions are returned,
                       shape (B, 1, vocab) -> cheap batched greedy decoding (see utils.greedy_generate).
            token_mask: (B, T) optional bool, True for real (non-pad) tokens; used by the MoE statistics.

        Returns:
            logits: (B, T, vocab_size)   (or (B, 1, vocab_size) with gather_positions)
            loss:   scalar cross-entropy (None if targets not given). The MoE balancing loss is NOT
                    included -> add `config.aux_loss_coef * model.aux_loss()` yourself when training.
        """
        B, T = input_ids.shape
        assert T <= self.config.n_ctx, f"Sequence length {T} exceeds n_ctx {self.config.n_ctx}"

        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.dropout(self.token_emb(input_ids) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x, token_mask)

        x = self.ln_final(x)
        if gather_positions is not None:
            x = x[torch.arange(B, device=x.device), gather_positions].unsqueeze(1)   # (B, 1, D)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss

    def aux_loss(self):
        """Sum of the MoE load-balancing losses of the last training forward; None for the dense model."""
        losses = [b.ffn.aux_loss for b in self.blocks
                  if isinstance(b.ffn, MoE) and b.ffn.aux_loss is not None]
        return sum(losses) / len(losses) if losses else None

    def set_usage_tracking(self, flag: bool):
        for block in self.blocks:
            if isinstance(block.ffn, MoE):
                block.ffn.track_usage = flag

    def get_expert_usage(self) -> dict:
        """
        Collect expert usage counts from all MoE blocks (only counted while usage tracking is on).

        Returns:
            dict mapping layer_idx -> usage_counts tensor (num_routed_experts,)
        """
        usage = {}
        for i, block in enumerate(self.blocks):
            if isinstance(block.ffn, MoE):
                usage[i] = block.ffn.expert_usage_counts.clone()
        return usage

    def reset_expert_usage(self):
        """Zero out all expert usage counters."""
        for block in self.blocks:
            if isinstance(block.ffn, MoE):
                block.ffn.expert_usage_counts.zero_()


def count_active_params(model: Transformer) -> int:
    """Parameters used by ONE token: everything except the routed experts that were not selected."""
    total = sum(p.numel() for p in model.parameters())
    for block in model.blocks:
        ffn = block.ffn
        if isinstance(ffn, MoE):
            routed = sum(p.numel() for p in ffn.routed_experts.parameters())
            total -= routed - routed * ffn.top_k // ffn.num_routed
    return total
