# From RNNs to Transformers

## Starting point: how a network learns

- A **gradient** tells you how much the output changes if you nudge the input.
  With many inputs you get a vector of partial derivatives. With many inputs
  *and* many outputs you get the **Jacobian** (a matrix of them). The
  **Hessian** is the second-derivative version, i.e. how the gradient itself
  changes.
- **Gradient descent:** start with random weights, find the slope of the loss,
  step downhill: `θ ← θ − η ∇J(θ)`. **SGD** does this on one sample or batch
  instead of the full dataset, which is cheaper, noisier and works fine.
- **Learning rate:** too small and it's slow, too big and it overshoots.
  Fixes: gradient clipping, weight regularization, normalization.
- **Backprop:** a forward pass gets the output, a backward pass pushes the
  error back layer by layer with the chain rule.

(The Jacobian came back later. I used ∂logits/∂target to *prove* a causal leak
in my BLT model, see [01](../01-transformers-from-scratch/#the-causal-leak-in-blt-the-most-interesting-bug).)

## Why RNNs weren't enough

An RNN reads one word at a time and carries a hidden state forward. Problems:
- **Vanishing gradients:** multiply many numbers < 1 and the signal from far
  back basically dies, so the model only learns short-range stuff.
- **Exploding gradients:** the opposite (>> 1). Rarer, and clipping fixes it.
- **Sequential:** you can't parallelize across the sequence.

And language is full of long-range links: pronouns ("I read the bestseller
and didn't enjoy *it*"), co-reference, cause/effect, time order, discourse.
"...she could finally print her ___" needs info from sentences back.

**LSTMs** add gates (forget / input / output) and a cell state. That mostly
fixes vanishing gradients and partly fixes long-distance dependencies, but
they're slow, complex, still struggle at very long range, and don't really
transfer-learn.

## Attention (the seq2seq version)

In encoder–decoder translation the whole source sentence gets squeezed into
one vector, an **information bottleneck**. Attention (Bahdanau et al.) lets
every decoder step look directly at all encoder states: score them, softmax
them, take a weighted sum. No bottleneck, a free alignment, and you can even
look at the attention weights to see what it's doing.

## Self-attention and the Transformer

Every token looks at every other token in the *same* sentence ("the animal
didn't cross the street because **it** was too tired", so *it* should attend
to *animal*).

- Each embedding is projected into a **query, key and value**:
  `Q = XW_Q, K = XW_K, V = XW_V`.
- `Attention(Q,K,V) = softmax(QKᵀ / √d_k) V`. The `√d_k` keeps the dot
  products from blowing up the softmax.
- **Multi-head:** run several of these in parallel with smaller dimensions,
  concat, then project with `W_O`. Different heads can pick up different
  relations.

Self-attention on its own is missing three things, and each gets its own fix:

| Missing | Fix |
|---|---|
| no notion of word order | positional encoding ([notes](03-positional-encoding.md)) |
| no non-linearity (it's all weighted sums) | a feed-forward network after every attention ([notes](06-ffn-and-moe.md)) |
| it can see future words | causal mask: set future scores to −∞ before softmax |

Plus **residual connections** (smoother loss landscape, gradients flow) and
**LayerNorm** ([notes](05-normalization.md)). In encoder–decoder models,
**cross-attention** uses decoder vectors as Q and encoder outputs as K and V.

**Wins:** parallel, handles long-range dependencies, and it scales, which is
what made transfer learning and pre-training work. **Costs:** attention is
quadratic in sequence length, and position has to be added by hand.

## Where the parameters actually go

This surprised me. For a ~1B model (vocab 32k, d=2048, 16 layers):

| Part | Share |
|---|---|
| FFN (`2 · d · 4d` per layer) | **~57%** |
| Attention (`4 · d · d` per layer) | ~29% |
| Token embedding + output layer | ~7% each |
| Positional embedding, norms, biases | <1% |

So most of a model is FFN, not attention. That's exactly why MoE targets the FFN.

## Did we "solve" long context?

Not really. **Lost in the middle:** models use info at the start and end of a
long context well, but performance drops when the relevant bit sits in the
middle, even for long-context models. That matters for long documents,
multi-document QA, codebases and long chats. It's also part of why retrieval
quality mattered so much in my [RAG project](../03-linguafranca-hop-probes/).
