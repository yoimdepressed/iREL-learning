# Optimizers

Training is: forward pass → loss → backprop for gradients → **update the
weights**. The optimizer is that last step. Really it answers two questions:
**which direction** to move, and **how far**.

## The progression

**Gradient descent:** `θ ← θ − η·g`. Too big an `η` and it oscillates or
diverges, too small and it crawls. In a long narrow ravine it bounces between
the walls instead of going down the middle.

**Momentum:** keep a running velocity of past gradients and step along it.
Consistent directions build up speed and the zig-zags cancel out. But it's
still **one learning rate for every parameter**, even though some parameters
are rarely updated (sparse) and others constantly (dense).

**AdaGrad:** a per-parameter learning rate, divided by the square root of the
*sum* of all past squared gradients. Rare parameters get bigger steps. The
problem is that the sum only grows, so the learning rate shrinks until
learning stops.

**RMSProp:** same idea, but an exponential **moving average** of squared
gradients instead of a sum, so it adapts without dying.

**Adam:** momentum (1st moment, *direction*) + RMSProp (2nd moment, *step
size*) + bias correction for the early steps. It answers both questions at
once and is the default for a reason.

**AdamW:** in Adam, L2 regularization gets added to the gradient, and then
Adam's per-parameter scaling *distorts* it, so weights don't decay uniformly.
AdamW **decouples** it: do the Adam step, then shrink the weights directly.
Clean, uniform regularization. This is what basically every LLM trains with.

## Where AdamW falls short → Muon

- It stores 2 extra numbers per parameter, so optimizer memory is about 2× the model.
- It treats every parameter as independent, but weights are **matrices**.
- In practice the momentum matrix is nearly **low-rank**: a few directions
  dominate and the rest barely move.

**Muon:** take the SGD-Nesterov momentum for each weight matrix and
**orthogonalize** it, using a few Newton–Schulz iterations to approximate
`UVᵀ` from its SVD. That spreads the update evenly across all directions
instead of letting a few dominate. It's used for hidden matrices only;
embeddings, the output head and norms still use AdamW.

Others worth knowing: Nesterov accelerated gradient, AdaDelta, and the families
in *Fantastic Pretraining Optimizers*: variance-reduced (MARS), memory-efficient
(Lion: sign of momentum, one buffer), and second-order (Sophia: diagonal
Hessian estimate with clipping).

## What I saw in my own runs

In [02·B](../02-moe-optimizers-decoding/#b-optimizers) I implemented AdamW,
MARS, Lion, Muon and Sophia-G from scratch (only `torch.optim.Optimizer` as a
base class) and raced them on the same data in the same order:
- **Muon won clearly**: it reached AdamW's final loss with ~55% of the data,
  and that held after tuning. This matches the "momentum is low-rank" argument.
- My AdamW matched PyTorch's to 2×10⁻⁷, which is a good habit: test a
  from-scratch optimizer against a reference before trusting any curve.
- **Tune before comparing.** MARS looked worse than AdamW until I swept both
  learning rates; then they tied.
- Lion and Sophia were worse at the learning rates I tried, and bigger ones
  diverged in fp16. I didn't try smaller ones, so I can't call them bad, only
  worse in my setup.
