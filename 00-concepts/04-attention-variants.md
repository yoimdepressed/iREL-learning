# Attention variants

Multi-head attention is great (parallel, long-range) but has two big costs:
- **Compute:** `O(n²)` in sequence length, since every token scores every
  other token.
- **Memory at inference:** the **KV cache**.

Almost every variant below is attacking one of those two.

## The KV cache

When generating token by token, the keys and values of old tokens never
change, so you store them instead of recomputing. That's a huge speed-up and
worth it in production, but it eats memory, it's annoying to code, and it's
only for inference.

```
KV cache = 2 × layers × kv_heads × d_head × seq_len × bytes_per_value
```

For a ~1B model with full MHA that's hundreds of MB per sequence, and it
grows with context length. So the game is: **shrink `kv_heads × d_head`**.

## Fewer K/V heads: MQA → GQA, and compressing: MLA

| | What's shared / stored | KV cache | Quality |
|---|---|---|---|
| **MHA** | every head has its own K, V | `2·L·h·d_h` per token | best (baseline) |
| **MQA** | *one* K, V for all query heads | `2·L·d_h`, so 1/h of MHA | drops, can be unstable to train |
| **GQA** | query heads in **G groups**, one K/V per group | `2·L·G·d_h` | close to MHA, speed close to MQA |
| **MLA** | cache a small **compressed latent** `c_KV` and up-project to K, V | `L·d_c` (tiny) | as good or better |

- **GQA** (Llama, Qwen, Mistral) is the sweet spot. Neat trick: you can turn
  an existing MHA checkpoint into GQA by **mean-pooling** the K/V heads in each
  group, then fine-tune briefly. The downside is picking `G`.
- **MLA** (DeepSeek, Kimi) compresses K and V jointly into a low-rank vector
  (down-project `W_DKV`, up-project `W_UK`, `W_UV`), and only that vector is
  cached. The up-projections can even be absorbed into the query and output
  matrices. The catch: you have to **pre-train with it**, since there's no
  converting an existing model.

## Making attention not quadratic

**Sliding window** (Longformer, Mistral). Each token attends to `w` neighbors,
so cost is `O(n·w)`. Stacking layers grows the receptive field, like a CNN.
Too small a `w` loses info, too big defeats the purpose. A *dilated* window
leaves gaps so some heads see further.

**Global tokens** (Longformer). A few chosen tokens (`[CLS]`, or the question
tokens in QA) attend to everything and everything attends to them. Which
tokens should be global depends on the task.

**Sparse** (Sparse Transformer). Window plus a stride. Great for images, but
irregular memory access is hard on GPUs. **DeepSeek's sparse attention**
instead picks the top-k tokens using a cheap, low-precision scoring head.

**BigBird.** Global + window + random tokens, which gives local and global
context together and is still linear.

**Linear attention.** Swap `exp(q·k)` for a kernel `φ(q)·φ(k)`. Then
`Σ φ(k)vᵀ` can be computed **once** and reused by every query, so the whole
thing is `O(n·d²)`, linear in n. In the causal case it's literally an **RNN**
with a matrix-shaped state `S_t = S_{t−1} + φ(k_t)v_tᵀ`: O(1) per token and no
KV cache at all. Why it underperforms:
- the state is a fixed `d×d` box, so recalling an arbitrary old token
  (needle-in-a-haystack) degrades
- softmax gives sharp weights while kernels spread attention out
- nothing is ever *forgotten*, things just pile up

That's why newer models (Qwen's Gated DeltaNet, Kimi Delta Attention) add
**gating and delta-rule updates** so the state can overwrite and forget, and
usually mix a few full-attention layers back in (hybrids).

## Compute tricks (same math, faster)

**FlashAttention** (tile the computation so it stays in fast GPU memory) and
**Ring Attention** (split long sequences across devices). These don't change
what attention computes, only how fast.

## What I saw in my own runs

In [01](../01-transformers-from-scratch/) I implemented MHA and **GQA (8 query
/ 2 KV heads)** using `repeat_interleave`. GQA saved exactly 786,432 parameters,
precisely the K/V projections theory predicts, with no measurable quality loss.
I *didn't* see its inference speed-up, because my greedy decoder had no KV
cache, so it recomputed everything each step anyway. Lesson: GQA's whole point
is the KV cache, so without one you get nothing.
