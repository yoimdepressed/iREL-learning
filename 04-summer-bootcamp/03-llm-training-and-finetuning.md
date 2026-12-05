# LLM training and fine-tuning

## Big picture

LLMs are trained in stages:

```
pretraining  ──►  fine-tuning (SFT)  ──►  alignment (RLHF / DPO / GRPO)
 "learn language"    "learn the task"        "learn what people prefer"
```

A model is just billions of **parameters** (weights). Every stage is the same
loop: forward pass → loss → backprop → update `θ ← θ − η ∇L`.

## Pretraining

Feed in huge amounts of text and train the model to **predict the next
token** ("The sky is" → "blue"). It's **self-supervised**: the text is its own
label, so nobody has to annotate anything. The loss is cross-entropy over
tokens:

```
L = − Σ log P(y_t | x, y_<t)
```

This is where grammar, world knowledge and general reasoning patterns come from.
The output is a **base model**.

## Fine-tuning

Start from the pretrained weights (not from zero) and keep training on a
smaller, targeted dataset. This is how a model learns to follow instructions,
do a specific task, adapt to a domain (medical, legal, code), or match a style.

### SFT (supervised fine-tuning)

Train on input → *good answer* pairs ("Explain gravity simply" → a nice human
answer). Same next-token loss. **Important:** SFT doesn't make the model
discover anything. It teaches it to **imitate good examples**. That's how
instruction-tuned chat models are made.

### Full fine-tuning vs PEFT

| | Full FT | PEFT |
|---|---|---|
| What's trained | every weight | a small set of new/selected params, the rest frozen |
| Memory | huge | small |
| Speed | slow | fast |
| Checkpoints | full model size | tiny adapters |
| Risk | can overwrite old knowledge | much less |
| Use when | lots of compute + data, deep change needed | most practical cases |

## PEFT methods

**LoRA (Low-Rank Adaptation).** Freeze the big weight matrix `W` and learn a
small low-rank update next to it:

```
W' = W + B·A        (A: r × d, B: d × r, with r tiny, like 8 or 16)
```

You train only A and B, so it uses a fraction of the memory and the adapter is
a few MB. Afterwards you can keep it separate, swap adapters, or merge `BA`
into `W`.

**QLoRA.** LoRA, but the frozen base model is loaded in **4-bit**. The base is
quantized and frozen, and the adapters still train in normal precision. This
is what makes fine-tuning big models on one consumer GPU possible.

**DoRA.** Splits each weight into **direction** and **magnitude** and adapts
both. LoRA mostly changes direction, but magnitude matters too, so DoRA often
beats LoRA at the same budget.

## Chat templates

Models don't see "chat bubbles", just one token stream. So conversations are
flattened into a template with special tokens, something like:

```
<bos> <system> You are helpful <user> Hello <assistant> Hi! <eos>
```

That tells the model who's speaking and where messages end. **Every model
family has its own template**, and if you fine-tune with the wrong one things
quietly break.

## Alignment: learning preferences

**RLHF.** Pretrain → SFT → humans rank several answers → train a **reward
model** on those rankings → use RL (usually PPO) to push the model towards
high-reward answers. It's learning *preference*, not just correctness, which
makes the model more helpful, polite and safe. It's also complicated and
finicky.

**DPO (Direct Preference Optimization).** Uses the same chosen/rejected pairs
but **skips the reward model and the RL**: directly raise the probability of
the chosen answer relative to the rejected one. Simpler, more stable, and very
popular.

**GRPO (Group Relative Policy Optimization).** RL without a separate critic or
value model. For one prompt, generate a **group** of answers, score them, and
reward each one by how it does *relative to the group*. Cheaper than PPO. This
is what DeepSeek-style reasoning training uses.

| | Learns from | Main goal |
|---|---|---|
| SFT | correct examples | imitate good answers |
| RLHF | human rankings → reward model → RL | match human preferences |
| DPO | chosen vs rejected pairs | prefer the better answer directly |
| GRPO | groups of sampled answers + a reward | improve relative to its own samples |

## Tools

- **Hugging Face:** the hub for models and datasets, plus the libraries:
  `transformers`, `datasets`, `peft`, `accelerate`. I used it constantly: every
  checkpoint in [01](../01-transformers-from-scratch/) and
  [02](../02-moe-optimizers-decoding/) is hosted there.
- **Unsloth:** makes LoRA/QLoRA fine-tuning much faster and lighter (custom
  kernels, memory tricks, optimized attention and gradients). It's the go-to
  for fine-tuning Llama-type models on a single GPU.

## My mental model

Pretraining teaches language, SFT teaches the task, preference training
teaches taste. LoRA/QLoRA/DoRA are just *cheaper ways* to do the fine-tuning
part.
