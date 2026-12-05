# 00 · Concepts: my notes

Short notes, in my own words, on the theory behind everything else in this
repo. For each topic: the main ideas, the bits that actually clicked for me,
and where I ended up implementing it.

| # | Topic | What's covered | Where I used it |
|---|---|---|---|
| 1 | [From RNNs to Transformers](01-rnns-to-transformers.md) | gradients and backprop, RNN/LSTM problems, seq2seq attention, self-attention, the full Transformer, where the parameters go | [01](../01-transformers-from-scratch/) |
| 2 | [Tokenization](02-tokenization.md) | what a token even is, WordPiece, Unigram/SentencePiece, BPE, byte-level BPE, tokenizer-free models, BLT | [01](../01-transformers-from-scratch/), [02·A](../02-moe-optimizers-decoding/#a-mixture-of-experts) |
| 3 | [Positional encoding](03-positional-encoding.md) | absolute, sinusoidal, relative (T5), RoPE, NoPE | [01](../01-transformers-from-scratch/) |
| 4 | [Attention variants](04-attention-variants.md) | KV cache, MQA, GQA, MLA, sliding window, sparse, BigBird, linear attention | [01](../01-transformers-from-scratch/) |
| 5 | [Normalization](05-normalization.md) | why normalize, BatchNorm, LayerNorm, RMSNorm, residuals, Pre-LN vs Post-LN, DeepNorm | [01](../01-transformers-from-scratch/) |
| 6 | [FFNs and Mixture of Experts](06-ffn-and-moe.md) | why the FFN exists, GLU family (SwiGLU etc.), MoE, routing, load balancing | [02·A](../02-moe-optimizers-decoding/#a-mixture-of-experts) |
| 7 | [Optimizers](07-optimizers.md) | GD, momentum, AdaGrad, RMSProp, Adam, AdamW, Muon | [02·B](../02-moe-optimizers-decoding/#b-optimizers) |

The way I think about it, a Transformer is just a stack of these pieces:

```
text ─► tokenizer ─► embeddings + position ─► [ norm ─► attention ─► + ─► norm ─► FFN / MoE ─► + ] × L ─► output
          (2)              (3)                    (5)       (4)               (5)      (6)
                                                                     trained with an optimizer (7)
```
