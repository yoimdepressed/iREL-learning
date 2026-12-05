# Positional encoding

Attention is order-blind: "dog bites man" and "man bites dog" look the same
without positions. But word order carries meaning, more in some languages
than others, plus modifiers, causality and time order. So position has to be
injected somehow.

## The options

**Learned absolute.** One trainable vector per position, added to the word
embedding. The model just memorizes those vectors, knows nothing about
*relative* distance, and has no idea what to do with positions it never saw
in training.

**Sinusoidal** (original Transformer). Fixed sin/cos waves at different
frequencies. The neat property is that `PE(pos+k)` is a *linear function* of
`PE(pos)`, so relative offsets are easy to learn in principle. It performs
about the same as learned embeddings and *might* extrapolate a bit, but not
far beyond the training length. No parameters.

**Relative (T5-style).** Instead of tagging each token, add a learned
**scalar bias to the attention score** based on the distance between the two
tokens. T5 uses 32 buckets that grow logarithmically up to 128. Past that,
everything shares a bucket, and later layers combine local info to "see"
further. It generalizes better across lengths, but it's more complex and
slower, and it's awkward for KV caching.

**RoPE** (Llama, Qwen, Mistral and most others). **Rotate** the query and key
vectors by an angle proportional to the position, in pairs of dimensions with
frequencies `θᵢ = 10000^(−2i/d)`. When you take `q·k`, the absolute rotations
cancel and only the **relative** angle is left. So you get absolute position
in, relative position out. It adds no parameters, attention naturally decays
with distance, and the geometry is easy to picture. The main cost is that it's
fiddlier to implement.

**NoPE.** No positional encoding at all. A causal mask is *already*
asymmetric (token t only sees ≤ t), and a model trained with SGD learns to
recover position from that. It tends to look like T5's relative pattern. It's
simple and generalizes to longer lengths surprisingly well. Recent models mix
it in: SmolLM3 skips RoPE every 4th layer, and some Kimi models use NoPE in
their MLA layers so they don't need RoPE retuning for long context.

## Quick comparison

| | Params | Relative info | Length extrapolation | Used in |
|---|---|---|---|---|
| Learned absolute | yes | no | bad | GPT, GPT-2 |
| Sinusoidal | no | indirectly | a little | original Transformer |
| T5 relative bias | yes (small) | yes | better | T5 |
| RoPE | no | yes | ok, extendable | almost everything now |
| NoPE | no | learned | good | mixed into recent models |

## What I saw in my own runs

In [01](../01-transformers-from-scratch/) I implemented sinusoidal and RoPE
(rotate-half on Q/K inside attention). RoPE added **zero** parameters (the
counts were identical) and gave the best training-time validation accuracy of
the BPE models (44.7% vs 40.8%). That fits a task where the answer depends on
`position mod 8`. The end-task difference was within single-seed noise though,
so I'd call it suggestive, not proven.
