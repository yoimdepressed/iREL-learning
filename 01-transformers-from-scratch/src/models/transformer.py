"""
transformer.py — Module 5: Full Encoder-Decoder Transformer
=============================================================
Assembles all previous modules into a complete Seq2Seq model.

Building blocks (in order of composition):
  FFN             — position-wise feed-forward network
  EncoderBlock    — Pre-LN: Norm→Attn→Add, Norm→FFN→Add
  DecoderBlock    — Pre-LN: Norm→SelfAttn→Add, Norm→CrossAttn→Add, Norm→FFN→Add
  Encoder         — embedding + SinusoidalPE + stack of EncoderBlocks
  Decoder         — embedding + SinusoidalPE + stack of DecoderBlocks
  Seq2SeqTransformer — Encoder + Decoder + final linear projection head

Config-driven design
---------------------
A single config dict controls which variant is built for C1–C5:

    CONFIG = {
        'pe_type'   : 'sinusoidal' | 'rope',
        'attn_type' : 'mha'        | 'gqa',
        'norm_type' : 'layernorm'  | 'rmsnorm',
    }

C1  →  sinusoidal + mha + layernorm   (base)
C2  →  rope       + mha + layernorm
C3  →  sinusoidal + gqa + layernorm
C4  →  sinusoidal + mha + rmsnorm
C5  →  sinusoidal + mha + layernorm   (same transformer; BLT wraps around it)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm       import get_norm
from .attention  import get_attention
from .positional import SinusoidalPE


# ---------------------------------------------------------------------------
# Feed-Forward Network
# ---------------------------------------------------------------------------

class FFN(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Formula:
        FFN(x) = Linear₂( GELU( Linear₁(x) ) )

    d_model → d_ff → d_model   (d_ff is typically 4 × d_model)

    Applied independently to each position (hence "position-wise").
    This is where most of the "memory" of the transformer lives.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1  = nn.Linear(d_model, d_ff)
        self.linear2  = nn.Linear(d_ff, d_model)
        self.dropout  = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


# ---------------------------------------------------------------------------
# Encoder Block  (Pre-Layer Norm)
# ---------------------------------------------------------------------------

class EncoderBlock(nn.Module):
    """
    One encoder layer with Pre-Layer Normalization.

    Pre-LN (vs Post-LN used in original paper):
        out = x + Sublayer( Norm(x) )   ← normalise BEFORE the sublayer
    This variant is much more stable to train without learning-rate warmup.

    Structure:
        ┌─────────────────────────────────────────┐
        │  x ──→ Norm₁ ──→ Self-Attention ──→ +x  │  (residual)
        │  x ──→ Norm₂ ──→ FFN            ──→ +x  │  (residual)
        └─────────────────────────────────────────┘
    """

    def __init__(
        self,
        d_model:      int,
        num_heads:    int,
        d_ff:         int,
        attn_type:    str   = 'mha',
        pe_type:      str   = 'sinusoidal',
        norm_type:    str   = 'layernorm',
        num_kv_heads: int   = 2,
        max_len:      int   = 1280,
        dropout:      float = 0.1,
    ):
        super().__init__()
        self.norm1 = get_norm(norm_type, d_model)
        self.norm2 = get_norm(norm_type, d_model)
        self.attn  = get_attention(
            attn_type, d_model, num_heads,
            num_kv_heads=num_kv_heads,
            pe_type=pe_type,
            max_len=max_len,
            dropout=dropout,
        )
        self.ffn     = FFN(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x:    torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # Pre-LN self-attention + residual
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), mask)
        x = x + self.dropout(attn_out)

        # Pre-LN FFN + residual
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Decoder Block  (Pre-Layer Norm)
# ---------------------------------------------------------------------------

class DecoderBlock(nn.Module):
    """
    One decoder layer.

    Three sub-layers:
        1. Masked Self-Attention   (attends only to past decoder positions)
        2. Cross-Attention         (attends to all encoder outputs)
        3. FFN

    Each wrapped in Pre-LN + residual.

    Structure:
        ┌────────────────────────────────────────────────────────┐
        │  x    ──→ Norm₁ ──→ Masked Self-Attn  ──→ +x          │
        │  x    ──→ Norm₂ ──→ Cross-Attn(enc)   ──→ +x          │
        │  x    ──→ Norm₃ ──→ FFN               ──→ +x          │
        └────────────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        d_model:      int,
        num_heads:    int,
        d_ff:         int,
        attn_type:    str   = 'mha',
        pe_type:      str   = 'sinusoidal',
        norm_type:    str   = 'layernorm',
        num_kv_heads: int   = 2,
        max_len:      int   = 1280,
        dropout:      float = 0.1,
    ):
        super().__init__()
        self.norm1 = get_norm(norm_type, d_model)
        self.norm2 = get_norm(norm_type, d_model)
        self.norm3 = get_norm(norm_type, d_model)

        # Self-attention (always MHA for decoder self-attn for simplicity;
        # in GQA config the encoder uses GQA but decoder cross-attn uses MHA.
        # Here we use the same attn_type for both to be consistent.)
        self.self_attn = get_attention(
            attn_type, d_model, num_heads,
            num_kv_heads=num_kv_heads,
            pe_type=pe_type,
            max_len=max_len,
            dropout=dropout,
        )
        # Cross-attention: Q from decoder, K/V from encoder
        # Cross-attn always uses MHA (encoder output has full H heads)
        self.cross_attn = get_attention(
            'mha', d_model, num_heads,
            pe_type='sinusoidal',    # cross-attn doesn't need positional encoding
            max_len=max_len,
            dropout=dropout,
        )
        self.ffn     = FFN(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x:         torch.Tensor,
        enc_out:   torch.Tensor,
        self_mask: torch.Tensor = None,   # causal mask for decoder self-attn
        cross_mask: torch.Tensor = None,  # padding mask for encoder output
    ) -> torch.Tensor:
        # 1. Masked self-attention
        sa_out, _ = self.self_attn(
            self.norm1(x), self.norm1(x), self.norm1(x), self_mask
        )
        x = x + self.dropout(sa_out)

        # 2. Cross-attention: Q=decoder, K=V=encoder
        ca_out, _ = self.cross_attn(
            self.norm2(x), enc_out, enc_out, cross_mask
        )
        x = x + self.dropout(ca_out)

        # 3. FFN
        x = x + self.dropout(self.ffn(self.norm3(x)))
        return x


# ---------------------------------------------------------------------------
# Encoder  (embedding + PE + N × EncoderBlock)
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    """
    Full encoder stack:
        token_embedding(src) → scale by √d_model
        → SinusoidalPE (or nothing extra for RoPE, which is inside attention)
        → N × EncoderBlock
        → final LayerNorm (Pre-LN style: normalise the top of the stack)
    """

    def __init__(
        self,
        vocab_size:   int,
        d_model:      int,
        num_layers:   int,
        num_heads:    int,
        d_ff:         int,
        attn_type:    str   = 'mha',
        pe_type:      str   = 'sinusoidal',
        norm_type:    str   = 'layernorm',
        num_kv_heads: int   = 2,
        max_len:      int   = 1280,
        dropout:      float = 0.1,
        pad_id:       int   = 0,
    ):
        super().__init__()
        self.d_model  = d_model
        self.pad_id   = pad_id
        self.pe_type  = pe_type.lower()

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pe        = SinusoidalPE(d_model, max_len, dropout=0.0)
        self.drop      = nn.Dropout(p=dropout)

        self.layers = nn.ModuleList([
            EncoderBlock(
                d_model, num_heads, d_ff,
                attn_type=attn_type,
                pe_type=pe_type,
                norm_type=norm_type,
                num_kv_heads=num_kv_heads,
                max_len=max_len,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = get_norm(norm_type, d_model)

    def forward(
        self,
        src:  torch.Tensor,           # (B, T_src)  token ids
        mask: torch.Tensor = None,    # (B, 1, 1, T_src)  padding mask
    ) -> torch.Tensor:
        # Embed + scale + positional encoding
        x = self.embedding(src) * math.sqrt(self.d_model)   # (B, T, D)

        if self.pe_type == 'sinusoidal':
            x = self.pe(x)           # adds sinusoidal PE
        else:
            x = self.drop(x)         # RoPE is applied inside each attention block

        for layer in self.layers:
            x = layer(x, mask)

        return self.final_norm(x)    # (B, T_src, D)


# ---------------------------------------------------------------------------
# Decoder  (embedding + PE + N × DecoderBlock)
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """
    Full decoder stack:
        token_embedding(tgt) → scale → PE
        → N × DecoderBlock (with masked self-attn + cross-attn)
        → final norm
    """

    def __init__(
        self,
        vocab_size:   int,
        d_model:      int,
        num_layers:   int,
        num_heads:    int,
        d_ff:         int,
        attn_type:    str   = 'mha',
        pe_type:      str   = 'sinusoidal',
        norm_type:    str   = 'layernorm',
        num_kv_heads: int   = 2,
        max_len:      int   = 1280,
        dropout:      float = 0.1,
        pad_id:       int   = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pe_type = pe_type.lower()

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pe        = SinusoidalPE(d_model, max_len, dropout=0.0)
        self.drop      = nn.Dropout(p=dropout)

        self.layers = nn.ModuleList([
            DecoderBlock(
                d_model, num_heads, d_ff,
                attn_type=attn_type,
                pe_type=pe_type,
                norm_type=norm_type,
                num_kv_heads=num_kv_heads,
                max_len=max_len,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = get_norm(norm_type, d_model)

    def forward(
        self,
        tgt:        torch.Tensor,           # (B, T_tgt) token ids
        enc_out:    torch.Tensor,           # (B, T_src, D) from encoder
        self_mask:  torch.Tensor = None,    # (B,1,T_tgt,T_tgt) causal
        cross_mask: torch.Tensor = None,    # (B,1,1,T_src) padding
    ) -> torch.Tensor:
        x = self.embedding(tgt) * math.sqrt(self.d_model)

        if self.pe_type == 'sinusoidal':
            x = self.pe(x)
        else:
            x = self.drop(x)

        for layer in self.layers:
            x = layer(x, enc_out, self_mask, cross_mask)

        return self.final_norm(x)    # (B, T_tgt, D)


# ---------------------------------------------------------------------------
# Full Seq2Seq Transformer
# ---------------------------------------------------------------------------

class Seq2SeqTransformer(nn.Module):
    """
    Complete Encoder-Decoder Transformer for the cipher → plaintext task.

    Parameters
    ----------
    enc_vocab_size : encoder vocabulary size (cipher BPE tokens or byte values)
    dec_vocab_size : decoder vocabulary size (plain BPE tokens or byte values)
    d_model        : hidden dimension (256 by default)
    num_enc_layers : number of encoder blocks
    num_dec_layers : number of decoder blocks
    num_heads      : number of attention heads
    d_ff           : feed-forward inner dimension (4 × d_model)
    attn_type      : 'mha' or 'gqa'
    pe_type        : 'sinusoidal' or 'rope'
    norm_type      : 'layernorm' or 'rmsnorm'
    num_kv_heads   : K/V heads for GQA (ignored if attn_type='mha')
    max_len        : maximum sequence length
    dropout        : dropout rate
    enc_pad_id     : padding token id for encoder input
    dec_pad_id     : padding token id for decoder input
    """

    def __init__(
        self,
        enc_vocab_size: int,
        dec_vocab_size: int,
        d_model:        int   = 256,
        num_enc_layers: int   = 4,
        num_dec_layers: int   = 4,
        num_heads:      int   = 8,
        d_ff:           int   = 1024,
        attn_type:      str   = 'mha',
        pe_type:        str   = 'sinusoidal',
        norm_type:      str   = 'layernorm',
        num_kv_heads:   int   = 2,
        max_len:        int   = 1280,
        dropout:        float = 0.1,
        enc_pad_id:     int   = 0,
        dec_pad_id:     int   = 0,
    ):
        super().__init__()
        self.d_model     = d_model
        self.dec_pad_id  = dec_pad_id

        enc_kwargs = dict(
            d_model=d_model, num_heads=num_heads, d_ff=d_ff,
            attn_type=attn_type, pe_type=pe_type, norm_type=norm_type,
            num_kv_heads=num_kv_heads, max_len=max_len, dropout=dropout,
        )
        self.encoder = Encoder(
            vocab_size=enc_vocab_size, num_layers=num_enc_layers,
            pad_id=enc_pad_id, **enc_kwargs
        )
        self.decoder = Decoder(
            vocab_size=dec_vocab_size, num_layers=num_dec_layers,
            pad_id=dec_pad_id, **enc_kwargs
        )
        # Final linear layer: maps each decoder hidden state → vocab logits
        self.output_proj = nn.Linear(d_model, dec_vocab_size)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform init for linear layers; normal init for embeddings."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=self.d_model ** -0.5)

    def forward(
        self,
        src:        torch.Tensor,          # (B, T_src)
        tgt:        torch.Tensor,          # (B, T_tgt)
        enc_mask:   torch.Tensor = None,   # (B,1,1,T_src) — padding mask
        dec_mask:   torch.Tensor = None,   # (B,1,T_tgt,T_tgt) — causal+padding
    ) -> torch.Tensor:
        """
        Returns logits of shape (B, T_tgt, dec_vocab_size).
        During training: pass tgt shifted right (<bos> + tokens).
        During inference: generate token-by-token with greedy/beam search.
        """
        enc_out = self.encoder(src, enc_mask)                  # (B, T_src, D)
        dec_out = self.decoder(tgt, enc_out, dec_mask, enc_mask) # (B, T_tgt, D)
        logits  = self.output_proj(dec_out)                    # (B, T_tgt, V)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        return f"params={self.count_parameters():,}"


# ---------------------------------------------------------------------------
# Config presets for C1–C5
# ---------------------------------------------------------------------------

# Maps config name → (attn_type, pe_type, norm_type)
CONFIG_MAP = {
    'C1': ('mha', 'sinusoidal', 'layernorm'),  # base
    'C2': ('mha', 'rope',       'layernorm'),  # change: PE
    'C3': ('gqa', 'sinusoidal', 'layernorm'),  # change: attention
    'C4': ('mha', 'sinusoidal', 'rmsnorm'),    # change: norm
    'C5': ('mha', 'sinusoidal', 'layernorm'),  # change: tokenisation (same arch as C1)
}


def build_model(
    config:         str,
    enc_vocab_size: int,
    dec_vocab_size: int,
    d_model:        int   = 256,
    num_enc_layers: int   = 4,
    num_dec_layers: int   = 4,
    num_heads:      int   = 8,
    d_ff:           int   = 1024,
    num_kv_heads:   int   = 2,
    max_len:        int   = 1280,
    dropout:        float = 0.1,
    enc_pad_id:     int   = 0,
    dec_pad_id:     int   = 0,
) -> Seq2SeqTransformer:
    """
    Build a Seq2SeqTransformer for the given config (C1–C5).
    Everything is identical except the three architectural flags.
    """
    attn_type, pe_type, norm_type = CONFIG_MAP[config.upper()]
    model = Seq2SeqTransformer(
        enc_vocab_size=enc_vocab_size,
        dec_vocab_size=dec_vocab_size,
        d_model=d_model,
        num_enc_layers=num_enc_layers,
        num_dec_layers=num_dec_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        attn_type=attn_type,
        pe_type=pe_type,
        norm_type=norm_type,
        num_kv_heads=num_kv_heads,
        max_len=max_len,
        dropout=dropout,
        enc_pad_id=enc_pad_id,
        dec_pad_id=dec_pad_id,
    )
    return model


# ---------------------------------------------------------------------------
# Sanity check  (python src/models/transformer.py)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    ENC_V, DEC_V = 500, 500
    B, T_src, T_tgt = 2, 20, 15
    D = 256

    # Dummy masks (all attend, no padding)
    enc_mask = torch.ones(B, 1, 1,    T_src, dtype=torch.bool)
    dec_mask = torch.tril(torch.ones(T_tgt, T_tgt, dtype=torch.bool)) \
                    .unsqueeze(0).unsqueeze(0).expand(B, -1, -1, -1)

    src = torch.randint(1, ENC_V, (B, T_src))
    tgt = torch.randint(1, DEC_V, (B, T_tgt))

    print("=" * 60)
    print("Module 5: Seq2SeqTransformer — All Config Checks")
    print("=" * 60)

    for cfg in ['C1', 'C2', 'C3', 'C4', 'C5']:
        attn, pe, norm = CONFIG_MAP[cfg]
        model = build_model(cfg, ENC_V, DEC_V, d_model=D,
                            num_enc_layers=2, num_dec_layers=2,
                            num_heads=8, d_ff=512,
                            max_len=64, dropout=0.0).to(device)

        src_, tgt_ = src.to(device), tgt.to(device)
        em, dm = enc_mask.to(device), dec_mask.to(device)

        logits = model(src_, tgt_, em, dm)

        assert logits.shape == (B, T_tgt, DEC_V), \
            f"{cfg}: expected {(B,T_tgt,DEC_V)}, got {tuple(logits.shape)}"

        # Check output is finite
        assert torch.isfinite(logits).all(), f"{cfg}: non-finite logits!"

        params = model.count_parameters()
        print(f"  {cfg}  [{attn:3s}|{pe:10s}|{norm:9s}]  "
              f"shape={tuple(logits.shape)}  params={params:,}  ✅")

    print("\n✅ All 5 config forward passes passed!")
