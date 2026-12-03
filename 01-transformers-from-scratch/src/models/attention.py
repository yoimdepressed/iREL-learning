"""
attention.py — Module 4: Attention Mechanisms
==============================================
Three building blocks, each a standalone nn.Module:

  ScaledDotProductAttention  — core formula used by both MHA and GQA
  MultiHeadAttention  (MHA)  — standard attention (C1, C2, C4, C5)
                               When pe_type='rope', applies RoPE to Q & K
  GroupedQueryAttention (GQA)— fewer K/V heads than Q heads (C3)
                               Each K/V head is shared by (H_q / H_kv) Q heads

No nn.MultiheadAttention or nn.Transformer used anywhere.

Attention formula:
    Attention(Q, K, V) = softmax( Q Kᵀ / √dₖ  +  mask ) · V
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .positional import RoPEPositionalEncoding


# ---------------------------------------------------------------------------
# 1. Scaled Dot-Product Attention  (shared by MHA and GQA)
# ---------------------------------------------------------------------------

class ScaledDotProductAttention(nn.Module):
    """
    Core attention formula:
        scores = Q Kᵀ / √dₖ
        if mask provided: scores[mask==False] = -∞
        weights = softmax(scores, dim=-1)
        output  = weights · V

    Inputs:
        Q : (B, H, T_q, d_k)
        K : (B, H, T_k, d_k)   — H may differ from Q's H in GQA
        V : (B, H, T_k, d_v)
        mask : (B, 1, T_q, T_k) bool — True = attend, False = block
    Output:
        out     : (B, H, T_q, d_v)
        weights : (B, H, T_q, T_k)  — attention distribution (for inspection)
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor = None,
    ):
        d_k = q.size(-1)
        # ── Scale: divide by √dₖ to prevent vanishing gradients ──────────
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # (B,H,T_q,T_k)

        # ── Mask: set blocked positions to -∞ so softmax → 0 ─────────────
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # ── Softmax over the key dimension ────────────────────────────────
        weights = F.softmax(scores, dim=-1)

        # Replace any NaN (rows that were fully masked → 0/0) with 0
        weights = torch.nan_to_num(weights, nan=0.0)
        weights = self.dropout(weights)

        # ── Weighted sum of values ────────────────────────────────────────
        out = torch.matmul(weights, v)   # (B, H, T_q, d_v)
        return out, weights


# ---------------------------------------------------------------------------
# 2. Multi-Head Attention  (C1 → sinusoidal,  C2 → RoPE,  C4, C5 → sinusoidal)
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """
    Standard Multi-Head Attention.

    Projects Q, K, V independently into `num_heads` subspaces of size d_head,
    runs ScaledDotProductAttention in parallel, then concatenates and projects.

    For C2 (RoPE): pass pe_type='rope' and d_head.
    The RoPE module rotates Q and K *after* their linear projections but
    *before* the dot-product, encoding relative position information.

    Parameters
    ----------
    d_model   : overall model dimension
    num_heads : number of attention heads  (d_model must be divisible by num_heads)
    pe_type   : 'sinusoidal' (default) or 'rope'
    max_len   : needed only when pe_type='rope', to pre-build the cos/sin tables
    dropout   : applied to attention weights
    """

    def __init__(
        self,
        d_model:   int,
        num_heads: int,
        pe_type:   str   = 'sinusoidal',
        max_len:   int   = 1280,
        dropout:   float = 0.1,
    ):
        super().__init__()
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"

        self.d_model   = d_model
        self.num_heads = num_heads
        self.d_head    = d_model // num_heads
        self.pe_type   = pe_type.lower()

        # Linear projections for Q, K, V, and output
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attn = ScaledDotProductAttention(dropout=dropout)

        # RoPE is only attached when pe_type == 'rope' (C2)
        self.rope = (
            RoPEPositionalEncoding(self.d_head, max_len=max_len)
            if self.pe_type == 'rope' else None
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, T, d_model)  →  (B, num_heads, T, d_head)
        """
        B, T, _ = x.shape
        x = x.view(B, T, self.num_heads, self.d_head)
        return x.transpose(1, 2)   # (B, H, T, d_head)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, num_heads, T, d_head)  →  (B, T, d_model)
        """
        B, H, T, dh = x.shape
        x = x.transpose(1, 2)                    # (B, T, H, d_head)
        return x.contiguous().view(B, T, H * dh) # (B, T, d_model)

    def forward(
        self,
        query:  torch.Tensor,
        key:    torch.Tensor,
        value:  torch.Tensor,
        mask:   torch.Tensor = None,
    ):
        """
        query  : (B, T_q, d_model)
        key    : (B, T_k, d_model)
        value  : (B, T_k, d_model)
        mask   : (B, 1, T_q, T_k) bool

        Returns
        -------
        out     : (B, T_q, d_model)
        weights : (B, H, T_q, T_k)
        """
        # Linear projections → split into heads
        Q = self._split_heads(self.W_q(query))   # (B, H, T_q, d_head)
        K = self._split_heads(self.W_k(key))     # (B, H, T_k, d_head)
        V = self._split_heads(self.W_v(value))   # (B, H, T_k, d_head)

        # Apply RoPE to Q and K (C2 only)
        if self.rope is not None:
            Q, K = self.rope(Q, K)

        # Scaled dot-product attention
        out, weights = self.attn(Q, K, V, mask)  # (B,H,T_q,d_head)

        # Merge heads → final linear projection
        out = self._merge_heads(out)             # (B, T_q, d_model)
        out = self.W_o(out)
        return out, weights

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, num_heads={self.num_heads}, "
                f"d_head={self.d_head}, pe_type={self.pe_type}")


# ---------------------------------------------------------------------------
# 3. Grouped-Query Attention  (C3)
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (Ainslie et al., 2023) — as used in LLaMA-2/3.

    Idea: instead of one K/V head per Q head (MHA), share each K/V head
    across a *group* of Q heads.

    Example:  num_heads=8, num_kv_heads=2
              → 4 Q heads share each K/V head
              → 4× fewer K/V parameters, faster inference

    Implementation:
        Project Q into (B, H_q, T, d_head)          H_q = num_heads
        Project K, V into (B, H_kv, T, d_head)      H_kv = num_kv_heads
        Expand K, V to (B, H_q, T, d_head) by repeating each H_kv head
            (H_q / H_kv) times along the head dimension.
        Then run standard ScaledDotProductAttention.

    Parameters
    ----------
    d_model      : model dimension
    num_heads    : number of query heads  (H_q)
    num_kv_heads : number of key/value heads  (H_kv, must divide H_q)
    """

    def __init__(
        self,
        d_model:      int,
        num_heads:    int,
        num_kv_heads: int,
        max_len:      int   = 1280,
        dropout:      float = 0.1,
    ):
        super().__init__()
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        assert num_heads % num_kv_heads == 0, \
            f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"

        self.d_model      = d_model
        self.num_heads    = num_heads        # H_q
        self.num_kv_heads = num_kv_heads     # H_kv
        self.d_head       = d_model // num_heads
        self.groups       = num_heads // num_kv_heads  # Q heads per KV head

        # Q projects to full H_q heads
        self.W_q = nn.Linear(d_model, num_heads    * self.d_head, bias=False)
        # K, V project to H_kv heads only (fewer parameters)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.d_head, bias=False)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.d_head, bias=False)
        # Output projects from full H_q heads back to d_model
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attn = ScaledDotProductAttention(dropout=dropout)

    def _split_heads(self, x: torch.Tensor, n_heads: int) -> torch.Tensor:
        """(B, T, n_heads*d_head) → (B, n_heads, T, d_head)"""
        B, T, _ = x.shape
        return x.view(B, T, n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, H, T, d_head) → (B, T, H*d_head)"""
        B, H, T, dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * dh)

    def forward(
        self,
        query:  torch.Tensor,
        key:    torch.Tensor,
        value:  torch.Tensor,
        mask:   torch.Tensor = None,
    ):
        """
        query  : (B, T_q, d_model)
        key    : (B, T_k, d_model)
        value  : (B, T_k, d_model)
        mask   : (B, 1, T_q, T_k) bool

        Returns
        -------
        out     : (B, T_q, d_model)
        weights : (B, H_q, T_q, T_k)
        """
        B = query.size(0)

        Q = self._split_heads(self.W_q(query), self.num_heads)       # (B, H_q,  T_q, d_head)
        K = self._split_heads(self.W_k(key),   self.num_kv_heads)    # (B, H_kv, T_k, d_head)
        V = self._split_heads(self.W_v(value), self.num_kv_heads)    # (B, H_kv, T_k, d_head)

        # Expand K and V: repeat each KV head `groups` times to match H_q
        # repeat_interleave: [kv0, kv1] → [kv0, kv0, kv0, kv0, kv1, kv1, kv1, kv1]
        K = K.repeat_interleave(self.groups, dim=1)   # (B, H_q, T_k, d_head)
        V = V.repeat_interleave(self.groups, dim=1)   # (B, H_q, T_k, d_head)

        out, weights = self.attn(Q, K, V, mask)       # (B, H_q, T_q, d_head)
        out = self._merge_heads(out)                  # (B, T_q, d_model)
        out = self.W_o(out)
        return out, weights

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, num_heads={self.num_heads}, "
                f"num_kv_heads={self.num_kv_heads}, groups={self.groups}")


# ---------------------------------------------------------------------------
# Factory helper — used by transformer.py to pick attention by config
# ---------------------------------------------------------------------------

def get_attention(
    attn_type:    str,
    d_model:      int,
    num_heads:    int,
    num_kv_heads: int   = 2,
    pe_type:      str   = 'sinusoidal',
    max_len:      int   = 1280,
    dropout:      float = 0.1,
) -> nn.Module:
    """
    attn_type : 'mha' or 'gqa'
    pe_type   : 'sinusoidal' or 'rope'  (only meaningful for MHA)
    """
    attn_type = attn_type.lower()
    if attn_type == 'mha':
        return MultiHeadAttention(d_model, num_heads, pe_type, max_len, dropout)
    elif attn_type == 'gqa':
        return GroupedQueryAttention(d_model, num_heads, num_kv_heads, max_len, dropout)
    else:
        raise ValueError(f"Unknown attn_type '{attn_type}'. Choose 'mha' or 'gqa'.")


# ---------------------------------------------------------------------------
# Sanity check  (python src/models/attention.py)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    torch.manual_seed(0)

    B, T_q, T_k, D = 2, 10, 12, 256
    H, H_kv         = 8, 2

    print("=" * 58)
    print("Module 4: Attention Mechanism Checks")
    print("=" * 58)

    # ── 1. ScaledDotProductAttention ──────────────────────────────────────
    print("\n[1] ScaledDotProductAttention")
    sdpa = ScaledDotProductAttention(dropout=0.0)
    q = torch.randn(B, H, T_q, D // H)
    k = torch.randn(B, H, T_k, D // H)
    v = torch.randn(B, H, T_k, D // H)
    out, w = sdpa(q, k, v)
    print(f"  out shape     : {tuple(out.shape)}")
    print(f"  weights shape : {tuple(w.shape)}")
    assert out.shape    == (B, H, T_q, D // H)
    assert w.shape      == (B, H, T_q, T_k)
    assert abs(w.sum(dim=-1).mean().item() - 1.0) < 1e-5, "Weights don't sum to 1!"
    print(f"  Weights sum=1 : ✅")

    # Causal mask test: upper triangle should be 0
    mask = torch.tril(torch.ones(T_q, T_q, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
    q2 = torch.randn(B, H, T_q, D // H)
    k2 = torch.randn(B, H, T_q, D // H)
    v2 = torch.randn(B, H, T_q, D // H)
    _, w2 = sdpa(q2, k2, v2, mask)
    upper_sum = w2[:, :, 0, 1:].abs().sum().item()   # row 0 should only attend to pos 0
    assert upper_sum < 1e-6, "Causal mask not working!"
    print(f"  Causal mask   : ✅")
    print(f"  ✅ PASS")

    # ── 2. MultiHeadAttention (sinusoidal) ────────────────────────────────
    print("\n[2] MultiHeadAttention — sinusoidal (C1/C4/C5)")
    mha = MultiHeadAttention(D, H, pe_type='sinusoidal', dropout=0.0)
    x_q = torch.randn(B, T_q, D)
    x_k = torch.randn(B, T_k, D)
    out_mha, w_mha = mha(x_q, x_k, x_k)
    print(f"  out shape     : {tuple(out_mha.shape)}")
    assert out_mha.shape == (B, T_q, D)
    param_count = sum(p.numel() for p in mha.parameters())
    print(f"  param count   : {param_count:,}  (= 4 × {D}×{D})")
    print(f"  ✅ PASS")

    # ── 3. MultiHeadAttention (RoPE) ──────────────────────────────────────
    print("\n[3] MultiHeadAttention — RoPE (C2)")
    mha_rope = MultiHeadAttention(D, H, pe_type='rope', max_len=64, dropout=0.0)
    out_rope, _ = mha_rope(x_q, x_q, x_q)   # self-attention
    print(f"  out shape     : {tuple(out_rope.shape)}")
    assert out_rope.shape == (B, T_q, D)
    assert mha_rope.rope is not None, "RoPE module not attached!"
    print(f"  RoPE attached : ✅")
    print(f"  ✅ PASS")

    # ── 4. GroupedQueryAttention ──────────────────────────────────────────
    print(f"\n[4] GroupedQueryAttention — H_q={H}, H_kv={H_kv}, groups={H//H_kv} (C3)")
    gqa = GroupedQueryAttention(D, H, H_kv, dropout=0.0)
    out_gqa, w_gqa = gqa(x_q, x_k, x_k)
    print(f"  out shape     : {tuple(out_gqa.shape)}")
    assert out_gqa.shape == (B, T_q, D)

    # GQA should have fewer K/V params than MHA
    mha_kv_params = sum(p.numel() for n, p in mha.named_parameters() if 'W_k' in n or 'W_v' in n)
    gqa_kv_params = sum(p.numel() for n, p in gqa.named_parameters() if 'W_k' in n or 'W_v' in n)
    print(f"  MHA K+V params: {mha_kv_params:,}")
    print(f"  GQA K+V params: {gqa_kv_params:,}  ({H_kv}/{H} of MHA)")
    assert gqa_kv_params == mha_kv_params * H_kv // H, "GQA param count wrong!"
    print(f"  KV reduction  : ✅  ({H // H_kv}× fewer KV parameters)")
    print(f"  ✅ PASS")

    # ── 5. Factory ────────────────────────────────────────────────────────
    print("\n[5] get_attention() factory")
    a1 = get_attention('mha', D, H, pe_type='sinusoidal')
    a2 = get_attention('mha', D, H, pe_type='rope',      max_len=128)
    a3 = get_attention('gqa', D, H, num_kv_heads=H_kv)
    print(f"  MHA-sin : {type(a1).__name__}, rope={a1.rope is None}")
    print(f"  MHA-rope: {type(a2).__name__}, rope={a2.rope is not None}")
    print(f"  GQA     : {type(a3).__name__}, groups={a3.groups}")
    print(f"  ✅ PASS")

    print("\n✅ All attention checks passed!")
