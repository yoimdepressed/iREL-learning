"""
positional.py — Module 3: Positional Encodings
================================================
Two positional encoding strategies used across C1–C5:

  SinusoidalPE  — classic fixed encoding, ADDED to token embeddings at input
                  (used in C1, C3, C4, C5)

  RoPEAttention — Rotary Position Embedding, applied INSIDE attention on Q & K
                  (used in C2 only; not added to embeddings)

Why positional encodings?
--------------------------
Transformers process all positions in parallel (no recurrence), so they have
no built-in notion of order. Positional encodings inject position information.

  Sinusoidal: each position gets a unique pattern of sines/cosines.
              Fixed (not learned), generalises to unseen lengths.

  RoPE:       rotates each Q and K vector by an angle proportional to position.
              Result: the dot-product QᵀK naturally encodes *relative* distance.
              This is why RoPE-based models (LLaMA, Gemma) generalise better
              to longer sequences than sinusoidal models.
"""

import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Sinusoidal Positional Encoding  (C1, C3, C4, C5)
# ---------------------------------------------------------------------------

class SinusoidalPE(nn.Module):
    """
    Fixed sinusoidal positional encoding (Vaswani et al., 2017).

    Formula:
        PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
        PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )

    The encoding is PRE-COMPUTED once and stored as a buffer (not a parameter),
    so it is never updated during training.

    Usage:
        pe = SinusoidalPE(d_model=256, max_len=1280)
        x  = embedding(tokens)   # (B, T, d_model)
        x  = pe(x)               # adds position info → (B, T, d_model)
    """

    def __init__(self, d_model: int, max_len: int = 1280, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build the (max_len, d_model) encoding table once
        pe = torch.zeros(max_len, d_model)                    # (T, D)
        position = torch.arange(0, max_len).unsqueeze(1)      # (T, 1)  — pos index

        # div_term: 10000^(2i/d_model), computed in log-space for stability
        i = torch.arange(0, d_model, 2)                       # even indices 0,2,4,...
        div_term = torch.exp(i * (-math.log(10000.0) / d_model))  # (D/2,)

        pe[:, 0::2] = torch.sin(position * div_term)          # even dims  → sin
        pe[:, 1::2] = torch.cos(position * div_term)          # odd  dims  → cos

        # Register as buffer: saved in state_dict, moved with .to(device),
        # but NOT treated as a learnable parameter.
        self.register_buffer('pe', pe.unsqueeze(0))            # (1, T, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, d_model)
        Adds the pre-computed positional encoding for the first T positions.
        """
        x = x + self.pe[:, :x.size(1), :]   # broadcast over batch
        return self.dropout(x)

    def extra_repr(self) -> str:
        T, D = self.pe.shape[1], self.pe.shape[2]
        return f"d_model={D}, max_len={T}"


# ---------------------------------------------------------------------------
# RoPE — Rotary Position Embedding  (C2 only)
# ---------------------------------------------------------------------------
# RoPE works differently from SinusoidalPE:
#   - NOT added to embeddings
#   - Applied INSIDE the attention module to Q and K vectors only
#   - Rotates pairs of dimensions by an angle = position × frequency
#
# How rotation encodes position:
#   Given query at position m and key at position n,
#   the dot product Q_m · K_n naturally produces cos(m-n)·|Q||K| terms,
#   meaning the attention score depends on the *relative distance* (m-n),
#   not absolute positions.  This is RoPE's main advantage.

def precompute_rope_freqs(
    d_head: int,
    max_len: int = 1280,
    base: float = 10000.0,
    device: torch.device = None,
) -> tuple:
    """
    Pre-compute the cosine and sine tables for RoPE.

    d_head : dimension of each attention head (d_model // num_heads)
    Returns two tensors of shape (1, 1, max_len, d_head):
        cos_table, sin_table
    Each Q/K vector will be element-wise multiplied by these.
    """
    # Frequencies: θ_i = 1 / (base^(2i / d_head))  for i = 0, 1, ..., d_head/2 - 1
    i = torch.arange(0, d_head, 2, dtype=torch.float32, device=device)  # (d_head/2,)
    theta = 1.0 / (base ** (i / d_head))                                  # (d_head/2,)

    # Position indices
    positions = torch.arange(max_len, dtype=torch.float32, device=device)  # (T,)

    # Outer product: freqs[pos, i] = pos * theta_i
    freqs = torch.outer(positions, theta)    # (T, d_head/2)

    # Duplicate for full d_head: [cos(θ₀), cos(θ₁), …, cos(θ₀), cos(θ₁), …]
    # Standard RoPE interleaves: each pair (2i, 2i+1) rotated by theta_i
    freqs_full = torch.cat([freqs, freqs], dim=-1)  # (T, d_head)

    cos_table = freqs_full.cos().unsqueeze(0).unsqueeze(0)  # (1,1,T,d_head)
    sin_table = freqs_full.sin().unsqueeze(0).unsqueeze(0)  # (1,1,T,d_head)
    return cos_table, sin_table


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotates the second half of the last dimension to implement the 2D rotation.

    For a vector [x1, x2, x3, x4, …] splits into:
        first_half  = [x1, x2]
        second_half = [x3, x4]
    Returns [-x3, -x4, x1, x2]

    Combined with the cos/sin multiply in apply_rope():
        x * cos + rotate_half(x) * sin
    This implements the 2D rotation matrix:
        [cos -sin] [x1]
        [sin  cos] [x2]
    for each consecutive pair of dimensions.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple:
    """
    Apply Rotary Position Embeddings to query and key tensors.

    Parameters
    ----------
    q, k : (B, num_heads, T, d_head)
    cos, sin : (1, 1, T, d_head)  — from precompute_rope_freqs()

    Returns
    -------
    q_rot, k_rot : same shape as q, k
    """
    # Slice to actual sequence length (cos/sin tables are max_len long)
    T = q.size(2)
    cos = cos[:, :, :T, :]   # (1,1,T,d_head)
    sin = sin[:, :, :T, :]

    q_rot = q * cos + _rotate_half(q) * sin
    k_rot = k * cos + _rotate_half(k) * sin
    return q_rot, k_rot


class RoPEPositionalEncoding(nn.Module):
    """
    Wrapper that pre-computes and stores RoPE frequency tables as buffers.
    Attach one instance to the attention module that uses C2.

    Usage (inside MultiHeadAttention.forward() for C2):
        q, k = self.rope(q, k)       # rotates Q and K in-place style
        # then proceed with scaled dot-product attention as normal
    """

    def __init__(self, d_head: int, max_len: int = 1280, base: float = 10000.0):
        super().__init__()
        self.d_head  = d_head
        self.max_len = max_len
        cos, sin = precompute_rope_freqs(d_head, max_len, base)
        self.register_buffer('cos_table', cos)   # (1,1,max_len,d_head)
        self.register_buffer('sin_table', sin)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple:
        """
        q, k : (B, H, T, d_head)
        Returns rotated (q, k) with the same shape.
        """
        return apply_rope(q, k, self.cos_table, self.sin_table)

    def extra_repr(self) -> str:
        return f"d_head={self.d_head}, max_len={self.max_len}"


# ---------------------------------------------------------------------------
# Sanity check  (python src/models/positional.py)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    torch.manual_seed(42)
    B, T, D = 2, 16, 256
    num_heads = 8
    d_head = D // num_heads   # 32

    print("=" * 55)
    print("Module 3: Positional Encoding Checks")
    print("=" * 55)

    # ── 1. SinusoidalPE ────────────────────────────────────────────────────
    print("\n[1] SinusoidalPE")
    pe = SinusoidalPE(d_model=D, max_len=1280, dropout=0.0)

    x = torch.zeros(B, T, D)       # start with zeros to isolate PE signal
    out = pe(x)

    print(f"  Input  shape : {tuple(x.shape)}")
    print(f"  Output shape : {tuple(out.shape)}")

    # Check uniqueness: every position should have a distinct encoding
    enc = pe.pe[0]          # (max_len, D)
    diffs = (enc[1:] - enc[:-1]).abs().sum(dim=-1)
    all_unique = (diffs > 0).all().item()
    print(f"  All positions unique : {all_unique}")
    assert all_unique, "Positional encodings are not unique!"

    # Check values are bounded in [-1, 1]
    assert enc.min() >= -1.0 - 1e-5 and enc.max() <= 1.0 + 1e-5, "Values out of [-1,1]!"
    print(f"  Values in [-1, 1]    : True")
    print(f"  ✅ PASS")

    # ── 2. RoPE: precompute ────────────────────────────────────────────────
    print("\n[2] RoPE — precompute_rope_freqs")
    cos_t, sin_t = precompute_rope_freqs(d_head, max_len=T)
    print(f"  cos_table shape : {tuple(cos_t.shape)}")
    print(f"  sin_table shape : {tuple(sin_t.shape)}")
    # cos²+sin² should equal 1 for each element
    identity = cos_t**2 + sin_t**2
    print(f"  cos²+sin²≈1 (max err): {(identity - 1).abs().max().item():.2e}")
    assert (identity - 1).abs().max() < 1e-5
    print(f"  ✅ PASS")

    # ── 3. RoPE: apply_rope ────────────────────────────────────────────────
    print("\n[3] apply_rope")
    q = torch.randn(B, num_heads, T, d_head)
    k = torch.randn(B, num_heads, T, d_head)
    q_rot, k_rot = apply_rope(q, k, cos_t, sin_t)
    print(f"  Q shape before/after : {tuple(q.shape)} → {tuple(q_rot.shape)}")
    print(f"  K shape before/after : {tuple(k.shape)} → {tuple(k_rot.shape)}")
    # Norms should be preserved (rotation is norm-preserving)
    q_norm_diff = (q.norm(dim=-1) - q_rot.norm(dim=-1)).abs().max().item()
    k_norm_diff = (k.norm(dim=-1) - k_rot.norm(dim=-1)).abs().max().item()
    print(f"  Q norm preserved (max err): {q_norm_diff:.2e}")
    print(f"  K norm preserved (max err): {k_norm_diff:.2e}")
    assert q_norm_diff < 1e-5 and k_norm_diff < 1e-5, "RoPE changed vector norms!"
    print(f"  ✅ PASS")

    # ── 4. RoPEPositionalEncoding module ──────────────────────────────────
    print("\n[4] RoPEPositionalEncoding module")
    rope = RoPEPositionalEncoding(d_head=d_head, max_len=1280)
    q2, k2 = rope(q, k)
    print(f"  Output shapes : q={tuple(q2.shape)}, k={tuple(k2.shape)}")
    print(f"  ✅ PASS")

    print("\n✅ All positional encoding checks passed!")
