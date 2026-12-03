# 01 · Transformers from Scratch

An encoder–decoder Transformer written from basic PyTorch operations (no
`nn.Transformer`, no `nn.MultiheadAttention`), with a from-scratch BPE
tokenizer and a Byte Latent Transformer (BLT). Five variants, each changing
exactly one component, are compared on a byte-level decryption task.

## What I learned

- **How every piece of a Transformer works**, because I wrote each one:
  scaled dot-product attention, multi-head attention, Grouped-Query Attention,
  sinusoidal positions, RoPE, LayerNorm, RMSNorm, Pre-LN blocks, and BPE.
- **Tokenization can matter more than architecture.** Subword BPE broke the
  8-bit alignment the task depends on. The four BPE models (C1–C4) all stayed
  near a random-English baseline, and the byte-level model reached 98.5%.
- **How to find a train/test information leak.** The first BLT model scored
  99.2% with teacher forcing but 1.7% with greedy decoding. I traced this to
  patch construction leaking future bytes, proved it with a Jacobian test, and
  fixed it (details below).
- **Know what each variant buys you.** GQA cut 786k parameters at no quality
  loss, and RMSNorm dropped the bias at no quality loss. Neither changed
  end-task accuracy within single-seed noise.

## The task

5,000 line-aligned pairs where the "source" is the plaintext encrypted with a
repeating-key byte XOR and written out as bits:

```
cipher[t] = plain[t] XOR key[t mod 8]      (8 binary characters per plaintext byte)
```

So the mapping is a fixed, position-indexed bijection: a model only has to
know which byte it is on and `t mod 8`. The real question is therefore
**whether each architecture preserves byte alignment**, not whether it can
model language. Split 80/10/10, seed 42. (The dataset itself is not included
in this repository.)

## The five configurations

| Config | Change from base | Positional | Attention | Norm | Tokenization | Params |
|---|---|---|---|---|---|---|
| C1 | — (base) | Sinusoidal | MHA | LayerNorm | Subword BPE | 13.51M |
| C2 | Positional | RoPE | MHA | LayerNorm | Subword BPE | 13.51M |
| C3 | Attention | Sinusoidal | GQA (8 q / 2 kv) | LayerNorm | Subword BPE | 12.73M |
| C4 | Normalization | Sinusoidal | MHA | RMSNorm | Subword BPE | 13.51M |
| C5 | Tokenization | Sinusoidal | MHA | LayerNorm | BLT (bytes → patches of 4) | 8.48M |

Shared: `d_model=256`, 4+4 layers, 8 heads, `d_ff=1024`, AdamW (lr 3e-4),
warm-up then cosine, label smoothing 0.1, up to 50 epochs with patience 5.

## Results (greedy decoding, held-out test)

| | C1 | C2 | C3 | C4 | C5 (BLT) |
|---|---|---|---|---|---|
| Bit accuracy | 0.634 | 0.637 | 0.636 | 0.641 | **0.985** |
| Mean Levenshtein | 87.3 | 89.0 | 87.2 | 88.1 | **7.3** |
| Time / epoch | 18.3 s | 19.9 s | 18.2 s | 17.5 s | **10.6 s** |
| GPU memory | 2.64 GB | 2.81 GB | 2.52 GB | 2.34 GB | **0.96 GB** |

![bit accuracy](outputs/plots/bit_acc.png)

**Why C1–C4 fail.** BPE on a `{0,1}` alphabet compresses to only ~3.7 bits per
token, so an average line needs ~1,215 tokens. With `max_len=256` the encoder
sees about 20% of the ciphertext. A random-English null baseline scores
0.565 bit accuracy, so C1's 0.634 is only marginally above chance. The model
writes fluent English that has nothing to do with the target:

```
TARGET: "The Feast of the Goat Spanish La fiesta del chivo is a novel..."
PRED  : "The first of the return of the re was presented by the United..."
```

The same C1 network trained on **bytes** reached 89.5% greedy accuracy, so the
architecture was never the bottleneck. The tokenizer was.

## The causal leak in BLT (the most interesting bug)

BLT pools every 4 bytes into one patch with bidirectional local attention. The
original decoder gave byte `t` its *own* patch as context. Byte `t` predicts
byte `t+1`, which for 3 of every 4 positions sits **inside that same patch**,
so the answer was in the input.

- **Symptom:** 99.2% teacher-forced accuracy, 1.7% greedy accuracy.
- **Proof:** I measured the Jacobian ∂logits[t] / ∂target[s]. It was
  block-diagonal instead of lower-triangular, and 12 of 16 positions leaked,
  exactly the `t mod 4 ∈ {0,1,2}` positions predicted.
- **Fix:** shift the decoder-side patch stream back by one whole patch, so byte
  `t` only sees patch `⌊t/4⌋ − 1`. After the fix, 0 of 16 positions leaked and
  changing future targets moved current logits by exactly 0.0.
- **Result:** 98.0% teacher-forced, 98.5% greedy. The two numbers now agree.
- A second fix was also needed: adding byte-level positional encoding to the
  local decoder, because mean-pooling erases within-patch order.

Lesson: in a patched autoregressive decoder, causality has to be checked at the
level of the prediction unit (bytes), not the latent unit (patches). A correct
patch-level causal mask gave no protection.

## Limitations

- C1–C4 differ by at most 0.007 bit accuracy. That's within single-seed noise,
  so their ranking is not conclusive.
- Greedy decoding without a KV cache, so GQA's inference-time speed-up is not
  visible.
- `max_len=256` bounds C1–C4 below what they could do with the full input.

## Code

```
src/
├── models/
│   ├── attention.py     # scaled dot-product attention, MHA, GQA
│   ├── positional.py    # sinusoidal PE, RoPE
│   ├── norm.py          # LayerNorm, RMSNorm
│   ├── transformer.py   # FFN, encoder/decoder blocks (Pre-LN), Seq2SeqTransformer
│   └── blt.py           # local encoder/decoder, global transformer, BLTTransformer
├── dataset.py           # BPE tokenizer from scratch, token and byte datasets
├── train.py             # training loop + W&B logging
└── utils.py             # metrics, greedy decoding, plots
evaluate.py              # greedy-decode evaluation of C1–C5
outputs/                 # plots, eval_results.json, trained BPE tokenizers
```

Every module has a `__main__` self-test:

```bash
pip install torch wandb nltk rouge-score matplotlib
python -m src.models.attention      # likewise norm, positional, transformer, blt
for C in C1 C2 C3 C4 C5; do python src/train.py --config $C --data_dir <data_dir>; done
python evaluate.py
```

## Runs and checkpoints

- Training logs: [W&B project](https://wandb.ai/yoganshetty6-iiit-hyderabad/anlp-assignment1)
- Checkpoints: [C1](https://huggingface.co/Yogansh6/anlp-assignment1-c1) ·
  [C2](https://huggingface.co/Yogansh6/anlp-assignment1-c2) ·
  [C3](https://huggingface.co/Yogansh6/anlp-assignment1-c3) ·
  [C4](https://huggingface.co/Yogansh6/anlp-assignment1-c4) ·
  [C5](https://huggingface.co/Yogansh6/anlp-assignment1-c5)
