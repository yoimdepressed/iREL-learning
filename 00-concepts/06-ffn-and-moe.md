# FFNs and Mixture of Experts

## Why the FFN is there

Attention is basically weighted averaging. Stack only attention layers and the
whole thing stays (nearly) linear. The **feed-forward network** after each
attention block adds the non-linearity, applied to each token on its own:

```
FFN(x) = max(0, x·W1 + b1)·W2 + b2        (d → 4d → d)
```

And as I noted in [the Transformer notes](01-rnns-to-transformers.md#where-the-parameters-actually-go),
this is **~57% of the parameters**. A lot of the model's "knowledge" lives here.

## Gated Linear Units (GLU family)

Idea borrowed from LSTM/GRU gates: let the input decide what to let through.

```
GLU(x)    = σ(xW) ⊙ (xV)          then project with W2
SwiGLU(x) = Swish(xW) ⊙ (xV)      Swish(x) = x·σ(x)
```

Variants just swap the gate function: Bilinear (no gate fn), ReGLU (ReLU),
GeGLU (GELU), **SwiGLU** (the one Llama, Qwen, Mistral and DeepSeek all use).
They have 3 matrices instead of 2, so the hidden size is cut to ~2/3 to keep
the parameter count the same.

Why do they work? The original paper literally says it attributes their
success "to divine benevolence". The usual guess is that input-dependent gating
gives token-specific transforms and acts like dynamic feature selection.

One catch: GLUs can produce huge **activation spikes** in early and late
layers. That's harmless in full precision but bad for **quantization**, since
one scale can't cover both normal values and spikes. (Some newer models
soft-cap the gate with `tanh`.)

## The problem MoE solves

A dense FFN uses *every* parameter for *every* token, whether it's "the" or a
hard math token. Scaling laws say more params is better, but compute grows
with params. **Mixture of Experts** splits the two: many FFNs ("experts"), and
each token only uses a few.

**Parts:**
- **Experts:** usually just FFNs. "Expert" is a bit of a misnomer: they don't
  neatly specialize in topics.
- **Router/gate:** a small linear layer. `G(x) = softmax(x·W_r)`, pick the
  top-k experts, output `Σ G(x)ᵢ · Eᵢ(x)` over the chosen ones.
- **Load balancer:** without it, the router keeps picking the same few
  experts, which get all the training while the rest starve.

**Routing styles:** hash routing (academic), **top-k token choice** (Switch
uses k=1, GShard and Mixtral k=2), expert choice (experts pick tokens), and RL
routing (old, not used now).

**Load balancing:** add noise to the router, cap each expert's capacity, or
add an **auxiliary loss** that pushes expert usage toward uniform. One version
penalizes the coefficient of variation of expert importance; Switch uses
`E · Σ fᵢ·Pᵢ`.

**DeepSeek-style MoE:** many *small* routed experts plus a few **shared
experts that every token always uses**, which gives a dense backbone plus
specialists.

**Why MoE took a while to catch on:** complex, heuristic training objectives,
and unstable training. Now nearly every frontier model is MoE.

## What I saw in my own runs

In [02·A](../02-moe-optimizers-decoding/#a-mixture-of-experts) I built a
drop-in MoE layer (top-1, top-2, shared+routed, and an equal-active-compute
version) with a Switch-style aux loss. What I learned by actually doing it:
- With top-1, **renormalizing the gate gives exactly 1, so the router gets
  zero gradient**. You have to keep the raw softmax probability (that's why
  Switch does it).
- Quality followed **active** parameters, not total.
- The **shared expert** variant matched dense with 18% less compute, which is
  the DeepSeek idea showing up even at small scale.
- Experts did **not** specialize by language (Vietnamese vs Japanese routing
  was almost identical), so the "misnomer" point is real.
