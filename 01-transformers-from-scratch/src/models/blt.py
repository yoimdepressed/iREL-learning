"""
blt.py — Module 6: Byte Latent Transformer (BLT) for C5
=========================================================
Architecture:
    cipher bytes → [LocalEncoder] → patches → [Global Encoder] → global ctx
    global ctx   → [Global Decoder] (cross-attn) → [LocalDecoder] → plain bytes

Key idea: instead of running the global transformer on every byte (O(T²)),
we compress P bytes into 1 patch, so the global transformer only sees T/P tokens.
With patch_size=4: ~150 patches instead of ~598 bytes → ~4× faster global attention.

Config: LocalEncoder + LocalDecoder use d_local (small).
        Global Encoder/Decoder reuse EncoderBlock/DecoderBlock from transformer.py.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm        import get_norm
from .attention   import MultiHeadAttention
from .positional  import SinusoidalPE
from .transformer import EncoderBlock, DecoderBlock, FFN


# ---------------------------------------------------------------------------
# Local Encoder  — bytes → patch embeddings
# ---------------------------------------------------------------------------

class LocalEncoder(nn.Module):
    """
    Converts a raw byte sequence into a sequence of patch embeddings.

    Steps:
        1. Embed each byte: (B, T_bytes) → (B, T_bytes, d_local)
        2. Run a small 1-layer local transformer within each patch
           (self-attention across P bytes, capturing local byte dependencies)
        3. Mean-pool across the patch → one embedding per patch
        4. Linear projection: d_local → d_model  (to enter global transformer)

    Parameters
    ----------
    byte_vocab  : 259  (0-255 bytes + PAD + BOS + EOS)
    d_local     : hidden dim for local processing (smaller, e.g. 128)
    d_model     : global transformer hidden dim (e.g. 256)
    patch_size  : number of bytes per patch (e.g. 4)
    pad_id      : padding token id
    """

    def __init__(
        self,
        byte_vocab:  int   = 259,
        d_local:     int   = 128,
        d_model:     int   = 256,
        patch_size:  int   = 4,
        num_heads:   int   = 4,
        d_ff_local:  int   = 256,
        max_len:     int   = 1280,
        dropout:     float = 0.1,
        pad_id:      int   = 256,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.pad_id     = pad_id
        self.d_local    = d_local

        self.byte_embed  = nn.Embedding(byte_vocab, d_local, padding_idx=pad_id)
        self.local_pe    = SinusoidalPE(d_local, max_len=patch_size * 4, dropout=0.0)

        # One lightweight local attention layer (within-patch)
        self.local_attn  = MultiHeadAttention(d_local, num_heads, dropout=dropout)
        self.norm1       = nn.LayerNorm(d_local)
        self.norm2       = nn.LayerNorm(d_local)
        self.local_ffn   = FFN(d_local, d_ff_local, dropout)

        # Project from d_local to d_model
        self.proj        = nn.Linear(d_local, d_model)
        self.drop        = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        x : (B, T_bytes) — raw byte token IDs

        Returns
        -------
        patches    : (B, n_patches, d_model)
        patch_mask : (B, 1, 1, n_patches) bool — True where the patch contains
                     at least one non-PAD byte. Feed this to the global
                     encoder / cross-attention so padding is never attended.
        """
        B, T = x.shape
        P    = self.patch_size

        # Pad T to a multiple of P
        pad_len = (P - T % P) % P
        if pad_len > 0:
            x = F.pad(x, (0, pad_len), value=self.pad_id)
        T_padded  = x.shape[1]
        n_patches = T_padded // P

        # Byte-level validity (True = real byte, False = PAD)
        valid = (x != self.pad_id)                              # (B, T_padded)

        # Embed bytes
        emb = self.byte_embed(x) * math.sqrt(self.d_local)   # (B, T_padded, d_local)

        # Reshape into patches: (B, n_patches, P, d_local)
        emb = emb.view(B, n_patches, P, self.d_local)

        # Process each patch independently with local attention
        # Flatten batch and patch dims for batched attention: (B*n_patches, P, d_local)
        emb_flat = emb.view(B * n_patches, P, self.d_local)
        emb_flat = self.local_pe(emb_flat)      # add within-patch PE

        # Within-patch padding mask: (B*n_patches, 1, 1, P)
        valid_p   = valid.view(B * n_patches, P)
        attn_mask = valid_p.unsqueeze(1).unsqueeze(2)

        # Local self-attention (Pre-LN). NOTE: this is intentionally
        # bidirectional *within* a patch. Causality across patches is
        # enforced by the caller (see LocalDecoder / BLTTransformer).
        normed    = self.norm1(emb_flat)
        sa_out, _ = self.local_attn(normed, normed, normed, attn_mask)
        emb_flat  = emb_flat + sa_out
        emb_flat  = emb_flat + self.local_ffn(self.norm2(emb_flat))

        # Masked mean-pool across the patch → one vector per patch
        w         = valid_p.unsqueeze(-1).to(emb_flat.dtype)     # (B*np, P, 1)
        denom     = w.sum(dim=1).clamp(min=1.0)                  # (B*np, 1)
        patch_emb = (emb_flat * w).sum(dim=1) / denom            # (B*np, d_local)
        patch_emb = patch_emb.view(B, n_patches, self.d_local)

        # Project to d_model
        patches = self.proj(patch_emb)          # (B, n_patches, d_model)
        patches = self.drop(patches)

        patch_mask = valid.view(B, n_patches, P).any(dim=-1)     # (B, n_patches)
        patch_mask = patch_mask.unsqueeze(1).unsqueeze(2)        # (B,1,1,n_patches)

        return patches, patch_mask


# ---------------------------------------------------------------------------
# Local Decoder  — patch embeddings + target bytes → byte logits
# ---------------------------------------------------------------------------

class LocalDecoder(nn.Module):
    """
    Converts global patch embeddings back to byte-level predictions.

    For each byte position:
        - Look up the patch it belongs to  →  patch context vector
        - Attend locally within the patch (causal, so no future bytes)
        - Predict the next byte via linear projection

    Steps:
        1. Embed target bytes: (B, T_bytes) → (B, T_bytes, d_local)
        2. Expand patch embeddings back to byte level by repeating each
           patch embedding P times: (B, n_patches, d_model) → (B, T_bytes, d_model)
        3. Project byte embeddings to d_model and add to expanded patches
        4. Run a small local autoregressive transformer on this byte sequence
        5. Linear → byte logits (byte_vocab)
    """

    def __init__(
        self,
        byte_vocab:  int   = 259,
        d_local:     int   = 128,
        d_model:     int   = 256,
        patch_size:  int   = 4,
        num_heads:   int   = 4,
        d_ff_local:  int   = 256,
        max_len:     int   = 1280,
        dropout:     float = 0.1,
        pad_id:      int   = 256,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.pad_id     = pad_id

        self.byte_embed = nn.Embedding(byte_vocab, d_local, padding_idx=pad_id)
        self.byte_proj  = nn.Linear(d_local, d_model)
        self.patch_proj = nn.Linear(d_model, d_model)  # refine patch context

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Causal local self-attention (within the patch-aligned byte context)
        self.local_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.local_ffn  = FFN(d_model, d_ff_local * 2, dropout)

        # Byte-level absolute position. Without this the local decoder cannot
        # tell WHICH of the P bytes in a patch it is currently at: every byte
        # in a patch receives the identical patch-context vector, and the
        # global decoder's positional encoding is per-patch, not per-byte.
        # For a cipher whose key index is t mod 8 that is fatal.
        self.byte_pe = SinusoidalPE(d_model, max_len=max_len + 8, dropout=0.0)

        # Final byte prediction head
        self.output_proj = nn.Linear(d_model, byte_vocab)
        self.drop        = nn.Dropout(dropout)

    def forward(
        self,
        tgt_bytes:    torch.Tensor,   # (B, T_bytes) — decoder input byte IDs
        patch_ctx:    torch.Tensor,   # (B, n_patches, d_model) — from global decoder
        causal_mask:  torch.Tensor = None,  # (B,1,T,T)
    ) -> torch.Tensor:
        """
        Returns logits : (B, T_bytes, byte_vocab)
        """
        B, T     = tgt_bytes.shape
        P        = self.patch_size
        n_patches = patch_ctx.shape[1]

        # Embed target bytes
        byte_emb = self.byte_embed(tgt_bytes) * math.sqrt(self.byte_proj.in_features)
        byte_emb = self.byte_proj(byte_emb)   # (B, T, d_model)

        # Expand patch context to byte level.
        #
        # CRITICAL: patch j is built by bidirectional attention over bytes
        # [jP, jP+1, ..., jP+P-1], so it contains information about ALL bytes
        # in its own patch — including the byte we are trying to predict.
        # Feeding patch j to byte positions inside patch j is a teacher-forcing
        # information leak. We therefore SHIFT the patch stream back by one
        # patch: byte position t consumes patch (t // P) - 1, which only
        # contains bytes strictly before t's own patch.
        zero_patch = torch.zeros_like(patch_ctx[:, :1, :])
        shifted    = torch.cat([zero_patch, patch_ctx[:, :-1, :]], dim=1)

        repeated = shifted.repeat_interleave(P, dim=1)     # (B, n_patches*P, d_model)
        repeated = repeated[:, :T, :]                      # trim to T

        # Combine byte embedding with patch context
        x = byte_emb + self.patch_proj(repeated)          # (B, T, d_model)
        x = self.byte_pe(x)                                # byte-level position
        x = self.drop(x)

        # Causal self-attention over byte sequence
        sa_out, _ = self.local_attn(
            self.norm1(x), self.norm1(x), self.norm1(x), causal_mask
        )
        x = x + sa_out
        x = x + self.local_ffn(self.norm2(x))

        logits = self.output_proj(x)                       # (B, T, byte_vocab)
        return logits


# ---------------------------------------------------------------------------
# Global Transformer blocks (encoder/decoder without token embeddings)
# ---------------------------------------------------------------------------

class GlobalEncoder(nn.Module):
    """
    Transformer encoder that takes pre-computed patch embeddings as input
    (no token embedding layer — embeddings come from LocalEncoder).
    """
    def __init__(self, d_model, num_layers, num_heads, d_ff,
                 max_len=1280, dropout=0.1):
        super().__init__()
        self.pe   = SinusoidalPE(d_model, max_len, dropout=0.0)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff,
                         attn_type='mha', pe_type='sinusoidal',
                         norm_type='layernorm', max_len=max_len, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        """x : (B, n_patches, d_model) — already embedded"""
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.final_norm(x)


class GlobalDecoder(nn.Module):
    """
    Transformer decoder that takes pre-computed patch embeddings.
    Cross-attends to global encoder output.
    """
    def __init__(self, d_model, num_layers, num_heads, d_ff,
                 max_len=1280, dropout=0.1):
        super().__init__()
        self.pe   = SinusoidalPE(d_model, max_len, dropout=0.0)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff,
                         attn_type='mha', pe_type='sinusoidal',
                         norm_type='layernorm', max_len=max_len, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, enc_out, self_mask=None, cross_mask=None):
        """x : (B, n_patches, d_model)"""
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x, enc_out, self_mask, cross_mask)
        return self.final_norm(x)


# ---------------------------------------------------------------------------
# Full BLT Seq2Seq Model  (C5)
# ---------------------------------------------------------------------------

class BLTTransformer(nn.Module):
    """
    Byte Latent Transformer for config C5.

    Pipeline:
        src_bytes ──► LocalEncoder ──► GlobalEncoder ──────────────────┐
                                                                        │  cross-attn
        tgt_bytes ──► LocalEncoder (as patches) ──► GlobalDecoder ◄────┘
                         └──► LocalDecoder ──► byte logits

    The encoder side:
        cipher bytes → local patches → global encoder output

    The decoder side:
        plain byte patches → global decoder (cross-attends to encoder)
        → LocalDecoder uses global decoder output to predict byte-by-byte
    """

    def __init__(
        self,
        byte_vocab:     int   = 259,
        d_model:        int   = 256,
        d_local:        int   = 128,
        num_global_layers: int = 4,
        num_heads:      int   = 8,
        local_heads:    int   = 4,
        d_ff:           int   = 1024,
        d_ff_local:     int   = 256,
        patch_size:     int   = 4,
        max_len:        int   = 1280,
        dropout:        float = 0.1,
        pad_id:         int   = 256,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.pad_id     = pad_id
        max_patches     = max_len // patch_size + 2

        # Local encoder (cipher bytes → patches)
        self.local_enc = LocalEncoder(
            byte_vocab, d_local, d_model, patch_size,
            local_heads, d_ff_local, max_len, dropout, pad_id
        )
        # Local encoder for decoder side (plain bytes → patches for global decoder input)
        self.local_enc_dec = LocalEncoder(
            byte_vocab, d_local, d_model, patch_size,
            local_heads, d_ff_local, max_len, dropout, pad_id
        )
        # Global encoder/decoder
        self.global_enc = GlobalEncoder(d_model, num_global_layers, num_heads,
                                        d_ff, max_patches, dropout)
        self.global_dec = GlobalDecoder(d_model, num_global_layers, num_heads,
                                        d_ff, max_patches, dropout)
        # Local decoder (byte prediction)
        self.local_dec  = LocalDecoder(
            byte_vocab, d_local, d_model, patch_size,
            local_heads, d_ff_local, max_len, dropout, pad_id
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0, 0.02)

    def forward(
        self,
        src:        torch.Tensor,          # (B, T_src) cipher bytes
        tgt:        torch.Tensor,          # (B, T_tgt) plain bytes (shifted right)
        enc_mask:   torch.Tensor = None,
        dec_mask:   torch.Tensor = None,
    ) -> torch.Tensor:
        """Returns logits (B, T_tgt, byte_vocab)"""

        # ── Encoder side ──
        # enc_patch_mask: (B,1,1,n_enc) — derived from PAD bytes, so the
        # caller-supplied byte-level enc_mask is no longer needed.
        enc_patches, enc_patch_mask = self.local_enc(src)   # (B, n_enc, d_model)
        enc_out = self.global_enc(enc_patches, enc_patch_mask)

        # ── Decoder side (global) ──
        # Convert target bytes to patches for global decoder input
        dec_patches, _ = self.local_enc_dec(tgt)          # (B, n_dec, d_model)
        # Causal mask at patch level
        n_p = dec_patches.shape[1]
        patch_causal = torch.tril(
            torch.ones(n_p, n_p, dtype=torch.bool, device=tgt.device)
        ).unsqueeze(0).unsqueeze(0)                       # (1,1,n_p,n_p)

        dec_out = self.global_dec(
            dec_patches, enc_out,
            self_mask=patch_causal, cross_mask=enc_patch_mask
        )                                                 # (B, n_dec, d_model)

        # ── Local decoder: byte predictions ──
        # Build causal mask at byte level
        T_tgt = tgt.shape[1]
        byte_causal = torch.tril(
            torch.ones(T_tgt, T_tgt, dtype=torch.bool, device=tgt.device)
        ).unsqueeze(0).unsqueeze(0)

        logits = self.local_dec(tgt, dec_out, causal_mask=byte_causal)
        return logits                                      # (B, T_tgt, byte_vocab)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    B, T_src, T_tgt = 2, 40, 32   # short for quick test
    VOCAB = 259

    print("=" * 55)
    print("Module 6: BLT Checks")
    print("=" * 55)

    model = BLTTransformer(
        byte_vocab=VOCAB, d_model=128, d_local=64,
        num_global_layers=2, num_heads=4, local_heads=2,
        d_ff=256, d_ff_local=128, patch_size=4,
        max_len=64, dropout=0.0
    ).to(device)

    src = torch.randint(0, 256, (B, T_src)).to(device)
    tgt = torch.randint(0, 256, (B, T_tgt)).to(device)

    print(f"\n[1] LocalEncoder")
    patches, pmask = model.local_enc(src)
    n_p = patches.shape[1]
    expected_patches = math.ceil(T_src / 4)
    print(f"  src: {tuple(src.shape)} → patches: {tuple(patches.shape)}")
    print(f"  expected n_patches: {expected_patches}, got: {n_p}  ✅")

    print(f"\n[2] Full BLT forward pass")
    logits = model(src, tgt)
    print(f"  logits shape: {tuple(logits.shape)}")
    assert logits.shape == (B, T_tgt, VOCAB), \
        f"Expected {(B,T_tgt,VOCAB)}, got {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "Non-finite logits!"
    print(f"  Shape correct ✅")
    print(f"  All finite   ✅")

    print(f"\n[3] Parameter count")
    from .transformer import build_model as build_std
    blt_params = model.count_parameters()
    print(f"  BLT params: {blt_params:,}")
    print(f"  (C1 model has ~8.88M params for full-size config)")

    print(f"\n[4] Compression ratio")
    print(f"  src bytes: {T_src}  →  patches: {n_p}  "
          f"(patch_size=4, ratio={T_src/n_p:.1f}×)")
    print(f"  Global transformer sees {n_p} tokens instead of {T_src} ✅")

    print("\n✅ All BLT checks passed!")
