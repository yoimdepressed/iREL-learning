# NLP: What I've Learned

A record of what I learned about language models this semester, as working code
and experiments. It follows one path, from building a model to looking inside
it when it goes wrong:

```
 build it  ──►  scale it  ──►  train it  ──►  make it generate  ──►  look inside it when it fails
   01            02·A           02·B            02·C                     03
```

It started at the iREL summer bootcamp, where seniors taught us the basics,
LLM fine-tuning, agents and how to use the ADA GPU cluster
(**[bootcamp notes](04-summer-bootcamp/)**). Before the code there are my
**[concept notes](00-concepts/)**, short write-ups
of the theory: tokenization, positional encodings, attention variants (KV
cache, GQA, MLA, linear attention), normalization, FFNs and MoE, and optimizers.
Each one links to where I implemented it.

| # | Topic | What's inside | Headline finding |
|---|---|---|---|
| [00](00-concepts/) | **Concept notes** | 7 short notes on the theory, from RNNs → Transformers to Muon | Most of a model's parameters sit in the FFN (~57%), not attention, which is exactly why MoE targets it. |
| [01](01-transformers-from-scratch/) | **Transformers from scratch** | Attention, MHA, GQA, RoPE, RMSNorm, BPE and a Byte Latent Transformer, all hand-written. A one-component-at-a-time ablation. | Tokenization beat every architectural change: byte-level BLT got 98.5% bit accuracy vs ~0.64 for BPE models. I also found and proved a causal leak in BLT's patching. |
| [02·A](02-moe-optimizers-decoding/#a-mixture-of-experts) | **Mixture of Experts** | 5 FFN variants (dense, top-1, top-2, shared+routed, equal-active) in a Vi/Ja→En translation model | Quality follows *active* parameters. A shared expert matches dense with 18% less compute. Experts don't split by language. |
| [02·B](02-moe-optimizers-decoding/#b-optimizers) | **Optimizers** | AdamW, MARS, Lion, Muon, Sophia-G written from scratch, plus a learning-rate sweep | Muon is ~1.8× more data-efficient than AdamW. MARS only looked worse until its learning rate was tuned. |
| [02·C](02-moe-optimizers-decoding/#c-decoding) | **Decoding** | Greedy, beam (1/2/4), top-k, top-p on Pythia-160M, without `generate()` | The most probable text loops; wider beams loop more. top-k 10 is the best balance. |
| [03](03-linguafranca-hop-probes/) | **Research project: LinguaFranca** | Probing an LLM's hidden states to catch a wrong reasoning step in multi-hop RAG, then repairing it with retrieval | A linear probe spots failing hops at AUROC 0.95 vs ≤0.78 for 3B–8B LLM judges, and lifts accuracy from 34% to 54%. |
| [04](04-summer-bootcamp/) | **Summer bootcamp notes** | What the iREL seniors taught us in the summer: NN basics, LLM fine-tuning (LoRA/QLoRA, RLHF/DPO/GRPO), prompting, scaling laws, agents and MCP, microservices, and using the ADA GPU cluster | Where it all started. |

---

## 03 · LinguaFranca: catching a model's mistakes from the inside

*Research project, built in a team of four: Navadeep Kiran, Havish Balaga,
Anish Racherla and me (Yogansh).*

**Problem.** Small LLMs answering two-step questions often write one fluent but
wrong step and build the answer on it:

```
Q:     When was the performer of "Doesn't Really Matter" born?
hop 1: The performer is Janet Jackson.            ✓
hop 2: Janet Jackson is an American singer.       ✗  fluent, but not a birth date
answer: American                                  ✗  (gold: May 16, 1966)
```

Existing repair methods (for example Doctor-RAG) only check *after* the whole
answer is written, by asking a second model to read it.

**Idea.** Read the generating model's own hidden states. When a step closes, a
linear probe on the layer-12 hidden state (mean over the step's tokens) gives
P(fail). If it's high, stop, retrieve evidence with that step's text, and
restart.

**Results** (Llama-3.2-3B-Instruct, 2WikiMultihopQA, HotpotQA out of domain):
- **Detection:** AUROC 0.947 / 0.925 (hop 1 / hop 2) vs at most 0.78 / 0.73 for
  zero- and few-shot judges up to 8B, and ≤0.73 for token-confidence signals
  (FLARE/DRAGIN-style). It flags a failure after ~54 generated tokens vs ~170
  for a judge. Each check takes ~9.5 ms and needs no second model.
- **Repair:** 2Wiki accuracy goes from 34.2% to 53.8%, against 50.8% for the
  best judge. On HotpotQA, +6.6 points.
- **Selectivity:** it matches "always restart" with 34% fewer restarts and half
  as many broken answers.
- **Causality (activation patching):** the probe's score follows interventions
  on the question's entity even when the step's words are held fixed. The
  entity information moves to later tokens around layer 13–14.
- **Limits:** a DeBERTa classifier fine-tuned on the same labels matches the
  probe, so the probe's edge is cost, not information. With equally tuned
  thresholds the judges tie it on accuracy, and out of domain detection is
  what degrades.

**What I learned from it:** how to design a probing study properly (grouped
splits, shuffled-label controls, calibration), how activation patching and
causal tracing work, and how to build a RAG pipeline with dense retrieval,
FAISS and a cross-encoder re-ranker. I also learned how to run fair
comparisons: same model, prompt and repair, with only the trigger varied, and
paired bootstrap confidence intervals.

Full pipeline, commands and results are in the [project README](03-linguafranca-hop-probes/README.md).
Data, hidden states and probes are on Hugging Face:
[AnishRacherla/LinguaFranca-Phase3](https://huggingface.co/datasets/AnishRacherla/LinguaFranca-Phase3).

---

## Skills, in one place

- **Model internals:** attention variants, positional encodings,
  normalization, tokenization (BPE, byte-level), BLT patching, MoE routing and
  load balancing
- **Training:** optimizer internals (Adam moments, sign updates,
  Newton–Schulz orthogonalization, Hessian estimates), LR schedules,
  mixed-precision pitfalls, controlled ablations
- **Generation:** greedy, beam, top-k and top-p; why likelihood and quality
  disagree
- **Interpretability:** linear probes, layer sweeps, activation patching, logit
  causal tracing
- **Retrieval and RAG:** TF-IDF, dense retrieval (MiniLM + FAISS),
  cross-encoder re-ranking, retrieval-triggered restarts
- **Experiment practice:** fixed seeds and data order, sanity checks against
  reference implementations, bootstrap CIs, honest reporting of noise and
  limitations, W&B logging, Hugging Face checkpoints

## Repository layout

```
00-concepts/                    my notes on the theory, one file per topic
01-transformers-from-scratch/   encoder–decoder Transformer + BLT, from basic PyTorch ops
02-moe-optimizers-decoding/     one uv project: MoE (part1), optimizers (part2), decoding (part3)
03-linguafranca-hop-probes/     team research project: probes, causal analysis, probe-triggered RAG
04-summer-bootcamp/             notes from the iREL summer bootcamp, taught by seniors
```

Each folder has its own README with setup, commands and results.
