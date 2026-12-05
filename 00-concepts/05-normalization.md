# Normalization

## Why bother?

Simple example: fit `y = a + b·x²`. If `x` is badly scaled, the loss surface
in `(a, b)` is a long, thin valley, and gradient descent zig-zags across it.
Normalize `x` to mean 0 and variance 1 and the valley becomes round, so
descent goes straight down.

Normalizing gives faster convergence, less sensitivity to feature scale, some
regularization, and better generalization.

## The types

| | Normalizes over | Notes |
|---|---|---|
| **BatchNorm** | each feature, **across the batch** | great for CNNs; awkward for variable-length text and small batches |
| **LayerNorm** | all features of **one token** | subtract mean, divide by std, then learnable scale γ and shift β. The Transformer default. |
| **RMSNorm** | one token, but **no mean subtraction** | divide by root-mean-square only, scale γ, no bias. Cheaper, works as well; used in Llama, Qwen and nearly every recent model. |
| **WeightNorm** | the **weights**, not activations | split each weight vector into magnitude `g` and direction `v/‖v‖` and learn them separately; per neuron |

## Residuals and where the norm goes

**Residual connection:** `x_{L+1} = x_L + F(x_L)`. The `+` gives gradients a
straight path back (additive beats multiplicative), which fights vanishing
gradients and smooths the loss landscape.

**Post-LN** (original): `LayerNorm(x + F(x))`. **Pre-LN** (modern):
`x + F(LayerNorm(x))`.

- Post-LN is unstable to train (vanishing or exploding gradients, needs a
  careful warm-up), but when it works it loses no information.
- Pre-LN is stable. The catch is that in deep stacks later layers start
  producing nearly the *same* representation (high cosine similarity), so
  depth gets partly wasted.

Fixes that try to get both:
- **DeepNorm:** Post-LN with the residual scaled up,
  `LayerNorm(α·x + F(x))`, where α depends on depth. This stabilizes even
  ~1000-layer networks.
- **HybridNorm:** the post-attention position turns out to be the most
  sensitive to norm type, so use LayerNorm there and the cheaper RMSNorm
  everywhere else.

## What I saw in my own runs

In [01](../01-transformers-from-scratch/) I wrote LayerNorm and RMSNorm myself
and used **Pre-LN** everywhere so training was stable without fussing over
warm-up. RMSNorm removed exactly 5,632 parameters (the biases) and quality
didn't change. That's the expected result, cheaper at no cost, and it's why
everyone switched.
