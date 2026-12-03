"""
norm.py — Module 2: Normalization Layers
==========================================
Two normalization modules, both built from scratch using basic PyTorch ops:

  LayerNorm  — used in C1, C2, C3, C5
  RMSNorm    — used in C4

Both are drop-in replacements for each other and expose the same interface:
    norm = LayerNorm(d_model)   or   norm = RMSNorm(d_model)
    out  = norm(x)              # x: (batch, seq_len, d_model)

Why these matter
----------------
Normalization stabilises training by controlling the scale of activations
before/after each sublayer. We use PRE-norm (apply norm before attention/FFN),
which is more stable than the original "post-norm" Transformer.

  Pre-norm block:  x + Sublayer(Norm(x))
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# LayerNorm  (used in C1, C2, C3, C5)
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """
    Standard Layer Normalization.

    Formula:
        μ  = mean(x,  dim=-1, keepdim=True)
        σ² = var(x,   dim=-1, keepdim=True)
        x̂  = (x - μ) / sqrt(σ² + ε)
        y  = γ * x̂ + β

    γ (gain) and β (bias) are learnable parameters initialised to 1 and 0.
    Normalises over the last dimension (d_model).
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps     = eps
        # Learnable scale and shift — same shape as the last dimension
        self.gamma = nn.Parameter(torch.ones(d_model))   # scale  (γ)
        self.beta  = nn.Parameter(torch.zeros(d_model))  # shift  (β)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (*, d_model)  — works for any number of leading dimensions
        """
        mean = x.mean(dim=-1, keepdim=True)              # (*, 1)
        # unbiased=False matches the standard LN definition
        var  = x.var(dim=-1, keepdim=True, unbiased=False)  # (*, 1)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)  # (*, d_model)
        return self.gamma * x_hat + self.beta

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, eps={self.eps}"


# ---------------------------------------------------------------------------
# RMSNorm  (used in C4)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """
    Root-Mean-Square Layer Normalization  (Zhang & Sennrich, 2019).
    Used in LLaMA, Gemma, and many modern LLMs.

    Key difference from LayerNorm:
        - No mean subtraction (re-centring)
        - Divides by the RMS of the inputs instead of std-dev

    Formula:
        RMS(x) = sqrt( mean(x², dim=-1) + ε )
        y      = (x / RMS(x)) * γ

    Advantages:
        - Slightly cheaper (no mean computation)
        - Often equally stable or better in practice
        - No bias term β needed
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps     = eps
        self.gamma   = nn.Parameter(torch.ones(d_model))  # scale only, no bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (*, d_model)
        """
        # mean of squares along last dim, then sqrt → RMS
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)  # (*, 1)
        return self.gamma * (x / rms)

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, eps={self.eps}"


# ---------------------------------------------------------------------------
# Factory helper — used by transformer.py to select norm by config
# ---------------------------------------------------------------------------

def get_norm(norm_type: str, d_model: int) -> nn.Module:
    """
    Returns the correct norm layer for a given config string.

    Parameters
    ----------
    norm_type : 'layernorm' or 'rmsnorm'
    d_model   : model hidden dimension
    """
    norm_type = norm_type.lower()
    if norm_type == 'layernorm':
        return LayerNorm(d_model)
    elif norm_type == 'rmsnorm':
        return RMSNorm(d_model)
    else:
        raise ValueError(f"Unknown norm_type '{norm_type}'. Choose 'layernorm' or 'rmsnorm'.")


# ---------------------------------------------------------------------------
# Sanity check  (python src/models/norm.py)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import math

    torch.manual_seed(0)
    B, T, D = 2, 10, 256
    x = torch.randn(B, T, D)

    print("=" * 55)
    print(f"Input shape : {tuple(x.shape)}")
    print("=" * 55)

    # ── LayerNorm ──
    ln = LayerNorm(D)
    y_ln = ln(x)
    print(f"\nLayerNorm output shape : {tuple(y_ln.shape)}")
    # After LN, each token's last dim should have mean≈0, std≈1
    mean_post = y_ln.mean(dim=-1)
    std_post  = y_ln.std(dim=-1)
    print(f"  Post-norm mean (should ≈ 0) : {mean_post.abs().max().item():.2e}")
    print(f"  Post-norm std  (should ≈ 1) : {(std_post - 1).abs().max().item():.2e}")

    # Gradient check
    y_ln.sum().backward()
    print(f"  gamma.grad is not None : {ln.gamma.grad is not None}")
    print(f"  beta.grad  is not None : {ln.beta.grad  is not None}")

    # ── RMSNorm ──
    rn = RMSNorm(D)
    y_rn = rn(x)
    print(f"\nRMSNorm output shape   : {tuple(y_rn.shape)}")
    rms_post = y_rn.pow(2).mean(dim=-1).sqrt()
    print(f"  Post-norm RMS (should ≈ 1) : {(rms_post - 1).abs().max().item():.2e}")
    y_rn.sum().backward()
    print(f"  gamma.grad is not None : {rn.gamma.grad is not None}")

    # ── Factory ──
    print(f"\nget_norm('layernorm', 64) → {type(get_norm('layernorm', 64)).__name__}")
    print(f"get_norm('rmsnorm',   64) → {type(get_norm('rmsnorm',   64)).__name__}")

    # ── Shape invariance (3D and 4D inputs) ──
    for shape in [(4, 16, D), (2, 8, 12, D)]:
        t = torch.randn(*shape)
        out = LayerNorm(D)(t)
        assert out.shape == t.shape, f"Shape mismatch for {shape}"
        out2 = RMSNorm(D)(t)
        assert out2.shape == t.shape
    print("\nShape invariance tests : OK")
    print("\n✅ All norm layer checks passed!")
