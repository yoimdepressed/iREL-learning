# 02 · Mixture of Experts, Optimizers and Decoding

One PyTorch codebase, three experiments, covering the three stages of a
language model's life:

| Chapter | Question | Code |
|---|---|---|
| [A. Mixture of Experts](#a-mixture-of-experts) | How do you add capacity without adding compute per token? | `src/part1/` |
| [B. Optimizers](#b-optimizers) | How much does the optimizer change what a model learns from the same data? | `src/part2/` |
| [C. Decoding](#c-decoding) | Once trained, how should a model pick its next token? | `src/part3/` |

Everything core is written from scratch: the MoE router and dispatch, all five
optimizers (only `torch.optim.Optimizer` used as a base class), and all decoding
strategies (only `model.forward()`, never `generate()`). Runs were on a single
Kaggle T4 GPU, one seed each. Where a difference is within noise, it says so.

---

## A. Mixture of Experts

**Setup.** A 6-layer decoder-only Transformer (d_model 512, ~35M params)
trained to translate **Vietnamese and Japanese → English**
(`belumind/en-vi-ja-curated-500k-triplets`), with a byte-level BPE tokenizer
(32k) because the inputs are not romanized. Only the feed-forward block changes
between variants, and every variant sees the same 30M tokens in the same order.

| FFN variant | total params | active params | test PPL ↓ | PPL vi | PPL ja | BLEU |
|---|---:|---:|---:|---:|---:|---:|
| V1 dense MLP | 35.42M | 35.42M | 19.39 | 14.66 | 25.63 | 24.0 |
| V2 4 experts, top-1 | 35.44M | 25.98M | 20.89 | 15.83 | 27.56 | 22.9 |
| V3 4 experts, top-2 | 35.44M | 29.14M | 20.19 | 15.21 | 26.80 | 23.3 |
| V4 1 shared + 3 routed (top-1) | 35.44M | 29.13M | 19.05 | 14.42 | 25.17 | 23.5 |
| V5 4 experts, top-2, same *active* as dense | 48.03M | 35.43M | **18.91** | 14.30 | 25.00 | 23.9 |

![part 1](report/figs/p1_main.png)

**What I learned**
- **Active parameters, not stored parameters, set quality.** With total params
  held equal, perplexity follows active params exactly: V2 > V3 > dense.
- **A shared expert is a cheap win.** V4 matches dense with 18% fewer active
  params, because every token still gets a dense path.
- **Extra experts at fixed compute help.** V5 has the same per-token compute as
  dense plus 36% more total params, and it is the best model.
- **Experts did not specialize by language.** The Vietnamese and Japanese
  routing distributions differ by a total-variation distance of only
  0.01–0.06 per layer. Load stays balanced overall (aux loss ≈ 1.0); the
  imbalance sits in the first two layers.
- **Implementation details matter.** With top-1 routing, re-normalizing the
  single gate weight gives exactly 1 and kills the router's gradient. That's
  why Switch uses the raw probability.
- Japanese is harder than Vietnamese in every variant (PPL ~25 vs ~14.5).
  BLEU differences between variants (≤1.1) are within noise.

![expert usage](report/figs/p1_usage.png)

## B. Optimizers

**Setup.** The dense model from A, trained from scratch for next-token
prediction on `browndw/human-ai-parallel-corpus` for one pass (40.4M tokens,
2,466 steps), with identical data order for every optimizer. Validation loss
and BLEU are logged every 0.1× of the data. One optimizer comes from each
family in *Fantastic Pretraining Optimizers and Where to Find Them*:

| Optimizer | Family | Final val loss ↓ | Val PPL |
|---|---|---:|---:|
| **Muon** | matrix-based (Newton–Schulz orthogonalization) | **4.034** (4.020 tuned) | 56.5 |
| AdamW | baseline | 4.278 (4.230 tuned) | 72.1 |
| MARS | variance-reduced AdamW | 4.369 (4.228 tuned) | 79.0 |
| Lion | memory-efficient (sign updates) | 5.004 | 149.0 |
| Sophia-G | second-order (Gauss–Newton–Bartlett Hessian) | 5.249 | 190.4 |

![part 2](report/figs/p2_main.png)

**What I learned**
- **Muon is about 1.8× more data-efficient than AdamW here.** It reaches
  AdamW's final loss after 55% of the data, and it stays best after a
  learning-rate sweep (0.21 nats ahead of tuned AdamW).
- **Tune before you compare.** MARS looked worse than AdamW until both were
  swept; tuned, they tie (4.228 vs 4.230). The deficit was the learning rate,
  not the algorithm.
- **Lion and Sophia need care.** Larger learning rates made both worse or
  diverged under fp16, and smaller ones were not tried. So this shows they
  were worse in this short, small-batch regime, not that they are bad.
- **Verify the from-scratch version against a reference.** My AdamW matches
  `torch.optim.AdamW` to 2×10⁻⁷ after 50 steps; that's a test only
  (`scripts/sanity_checks.py`).
- BLEU on short continuations (0.5–2.3) is too noisy to rank optimizers, so
  the conclusions rest on validation loss.

![sweep](report/figs/p2_sweep.png)

## C. Decoding

**Setup.** `EleutherAI/pythia-160m`, unchanged. 1,000 ROCStories prompts (first
two sentences), 64 new tokens each, scored against the human continuation
(reference PPL 30.86).

| Strategy | gen PPL | token F1 | distinct-2 ↑ | 4-gram repetition ↓ | s / story |
|---|---:|---:|---:|---:|---:|
| greedy | 2.04 | 0.104 | 0.086 | 0.640 | 0.74 |
| top-k k=10 | 7.47 | **0.180** | 0.364 | 0.024 | 0.74 |
| top-k k=50 | 13.22 | 0.176 | 0.482 | 0.008 | 0.74 |
| top-p p=0.8 | 13.59 | 0.175 | 0.513 | 0.008 | 0.74 |
| top-p p=0.95 | 29.54 | 0.164 | **0.635** | **0.004** | 0.74 |
| beam B=1 | 2.04 | 0.104 | 0.086 | 0.640 | 0.75 |
| beam B=2 | 1.89 | 0.094 | 0.080 | 0.635 | 0.87 |
| beam B=4 | 1.75 | 0.084 | 0.073 | 0.673 | 1.31 |

![part 3](report/figs/p3_main.png)

**What I learned**
- **The most probable text isn't human-like text.** Greedy and beam search
  fall into loops ("He had been a pilot for a long time. He had been a pilot
  for a long time…"). 64% of their 4-grams repeat, and their perplexity (~2)
  is far below human text (~31).
- **Wider beams make this worse, not better.** Beams find even more probable
  loops: PPL drops, repetition rises, and F1 falls.
- **Sampling trades coherence for diversity.** top-p 0.95 is close to human
  perplexity but drifts off-topic. top-k 10 is the best compromise here.
- **Beam search cost** grows roughly linearly with width when beams run as one
  batch (0.75 → 0.87 → 1.31 s/story). This code has no KV cache, so the
  per-step cost grows with prefix length too.
- Greedy equals beam B=1 exactly, which is a useful correctness check.

Raw generations: `assets/part3_samples/` (first 15 per strategy), with the full
set on Hugging Face (link below).

---

## Running it

Uses [uv](https://docs.astral.sh/uv/). Add `--debug` to any command for a tiny
CPU smoke test.

```bash
uv sync
uv run python scripts/sanity_checks.py                 # correctness checks, CPU, ~30 s

uv run python main.py --part 1 --variant 1             # MoE: train variants 1..5
uv run python main.py --part 1 --variant 1 --mode eval # PPL + BLEU + expert heatmaps
uv run python main.py --part 1 --mode plot

uv run python main.py --part 2 --optimizer muon        # adamw | mars | lion | muon | sophia
uv run python main.py --part 2 --mode plot

uv run python main.py --part 3 --strategy all          # every decoding config in configs/part3.yaml
```

The long runs used the Kaggle notebooks in `notebooks/`.
`report/make_figs.py` rebuilds the figures from `assets/`.

```
src/
├── part1/   model.py (Transformer + MLP/MoE), tokenizer.py, dataset.py, train.py, evaluate.py, analysis.py
├── part2/   optimizers.py (AdamW, MARS, Lion, Muon, Sophia-G), train.py, plot.py
├── part3/   decoding.py (greedy, top-k, top-p, beam), evaluate.py, plot.py
├── utils.py, hub.py, persist.py   # shared helpers, HF upload, resumable Kaggle runs
configs/     # YAML hyper-parameters per experiment
scripts/     # sanity checks, train/test overlap check, benchmark
assets/      # result JSON/markdown, plots, heatmaps, tokenizers, sample generations
```

## Runs and checkpoints

**W&B:** [MoE](https://wandb.ai/yoganshetty6-iiit-hyderabad/anlp-a2-part1) ·
[optimizers + sweep](https://wandb.ai/yoganshetty6-iiit-hyderabad/anlp-a2-part2) ·
[decoding](https://wandb.ai/yoganshetty6-iiit-hyderabad/anlp-a2-part3)

**Hugging Face:**

| | Checkpoint |
|---|---|
| MoE V1 dense | [link](https://huggingface.co/Yogansh6/2024101006-anlp-a2-p1-dense-mlp) |
| MoE V2 top-1 | [link](https://huggingface.co/Yogansh6/2024101006-anlp-a2-p1-moe-4experts-top1) |
| MoE V3 top-2 | [link](https://huggingface.co/Yogansh6/2024101006-anlp-a2-p1-moe-4experts-top2) |
| MoE V4 shared + routed | [link](https://huggingface.co/Yogansh6/2024101006-anlp-a2-p1-moe-1shared-3routed) |
| MoE V5 same active | [link](https://huggingface.co/Yogansh6/2024101006-anlp-a2-p1-moe-same-active-params) |
| AdamW · MARS · Lion · Muon · Sophia | [AdamW](https://huggingface.co/Yogansh6/2024101006-anlp-a2-opt-p2-adamw) · [MARS](https://huggingface.co/Yogansh6/2024101006-anlp-a2-opt-p2-mars) · [Lion](https://huggingface.co/Yogansh6/2024101006-anlp-a2-opt-p2-lion) · [Muon](https://huggingface.co/Yogansh6/2024101006-anlp-a2-opt-p2-muon) · [Sophia](https://huggingface.co/Yogansh6/2024101006-anlp-a2-opt-p2-sophia) |
| Decoding generations | [dataset](https://huggingface.co/datasets/Yogansh6/2024101006-anlp-a2-p3-generations) |
