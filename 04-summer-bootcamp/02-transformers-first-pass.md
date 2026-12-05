# Transformers, first pass

This was my first proper walk through *Attention Is All You Need* (2017). I
went much deeper later in [00-concepts](../00-concepts/01-rnns-to-transformers.md).

## Why RNNs needed replacing

RNNs read left to right and try to remember through a hidden state, but older
words fade. In "The **cat** that sat on the mat **was hungry**", by the time
it reaches "was hungry" it has mostly forgotten "cat". The Transformer drops
the left-to-right reading and looks at **all words at once**, deciding which
ones matter to each other.

## Attention, in plain words

Reading "The animal didn't cross the street because **it** was too tired",
your brain links *it* → *animal* by looking back. Attention gives a network
that same ability. For every word:

- **Query (Q):** what am I looking for?
- **Key (K):** what do I advertise about myself?
- **Value (V):** what do I actually hand over?

```
Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
```

Q·K gives "how much should word A care about word B". Divide by √d_k so the
numbers don't explode, apply softmax to get weights, then take a weighted
average of the values.

## Multi-head attention

The paper uses **8 heads** in parallel, because one head can only look for one
kind of relationship at a time. With 8, different heads can pick up grammar,
which words refer to the same thing, who's doing the action, and so on.

## The pieces

- **Embeddings:** words become vectors (512 numbers in the paper), with similar
  words close together.
- **Positional encoding:** since everything is read at once, order gets lost.
  Adding sine/cosine patterns per position makes "dog bites man" differ from
  "man bites dog".
- **Add & Norm (residuals):** add each sub-layer's input back to its output.
  It's a shortcut that keeps gradients flowing (a fix for vanishing gradients).
- **Feed-forward network:** a small 2-layer ReLU network applied to each
  position separately, with the same weights everywhere.
- **Masked self-attention (decoder):** while generating word 4 you can't peek at
  5, 6, 7, so their scores are set to −∞ and softmax makes them 0.
- **Cross-attention:** the decoder reads the encoder. Q comes from the decoder,
  K and V from the encoder. That's how "The cat is hungry" gets linked to
  "Die Katze ist hungrig".

## Why it beats RNNs

- **Path length:** in an RNN, word 1 reaches word 100 through 99 steps (O(n)).
  In a Transformer it's one direct hop (O(1)).
- **Parallel:** all positions are processed at once, so it trains far faster.
  The paper hit state-of-the-art translation in about 12 hours on 8 P100 GPUs.
