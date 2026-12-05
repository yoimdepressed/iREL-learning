# Prompting, scaling laws and hyperparameters

## Prompt engineering

Getting better, more reliable output from an LLM **without retraining it**,
just by writing better instructions. A prompt can carry the task, a role,
context, examples, rules and an output format.

| Technique | What it is |
|---|---|
| **Context** | background, audience level, domain, the data to use. More relevant context gives more targeted answers. |
| **Role prompting** | "act as a code reviewer / teacher / researcher". It changes tone and depth. |
| **Constraints** | "bullets only", "under 100 words", "no comments in code" |
| **Structured output** | force a fixed shape: definition → intuition → example → limitations |
| **Zero-shot** | just the instruction, no examples |
| **One-/few-shot** | show 1 or a few examples first, so the model copies the pattern. Great when format matters. |
| **In-context learning** | what few-shot really is: the model picks up the task *from the prompt*. **No weights change**; it's temporary, inside the context window. |
| **Chain of Thought** | get it to reason step by step first. Helps with math, logic and planning. |
| **ReAct** | Reason + Act: think → call a tool → observe → think again, until done. This is the basic loop of agents ([next notes](05-agents-and-mcp.md)). |
| **Iteration** | prompts get good by tweaking wording, examples, constraints and format |

Good prompts have a clear task, enough context, an explicit format and examples
when the task is tricky. Bad ones are vague, contradictory or full of hidden
assumptions.

## Scaling laws

How loss changes as you increase **parameters (N)**, **data (D)** and
**compute (C)**. They're **empirical** trends, not physics, but they're
remarkably consistent: loss falls as a **power law**,

```
L(N) ≈ A / N^α + B      L(D) ≈ A / D^β + B      L(C) ≈ A / C^γ + B
C ≈ 6 · N · D           (training compute ∝ params × tokens)
```

- **Diminishing returns:** it keeps improving, but each step costs more.
- **Compute-optimal:** with a fixed budget, the question isn't "how big" but
  "how should I split compute between model size and data?"
- **Emergent abilities:** some skills (few-shot, reasoning, coding) seem to
  show up suddenly at scale, even though the loss itself moves smoothly.

They're used to plan: how much data, what model size, how much compute to budget.

## Chinchilla (*Training Compute-Optimal LLMs*)

The big message: **most large models were too big for how little data they
were trained on**, i.e. undertrained.

- They trained 400+ models (70M → 16B params, 5B → 500B tokens) to find the
  best split under a fixed compute budget.
- Result: **parameters and tokens should grow together**. Double the model,
  double the tokens. The rule of thumb that came out of it is **~20 tokens per
  parameter**.
- **Chinchilla** (70B) used the same compute as Gopher (280B) but 4× more data,
  and beat it.

So don't scale parameters alone. Balance size and data for your compute.
(The optimizer comparison in [02·B](../02-moe-optimizers-decoding/#b-optimizers)
tracks loss against tokens seen for the same reason: data is half the story.)

## Hyperparameters

**Parameters are learned; hyperparameters are chosen before training.** They
decide speed, stability, final loss and over- or underfitting.

| Group | The knobs |
|---|---|
| **Optimization** | learning rate (*the* most important one: too small is slow, too big diverges), LR schedule (constant / linear / cosine / warmup-then-decay), warmup steps, batch size, gradient accumulation (fake a big batch on small memory), optimizer (SGD/Adam/AdamW + β1, β2, ε, weight decay), gradient clipping, steps, epochs |
| **Architecture** | layers, hidden size, attention heads, FFN size, context length, vocab size, positional encoding, activation (ReLU/GELU/SwiGLU) |
| **Regularization** | dropout, weight decay, label smoothing, early stopping |
| **Data** | sequence length, data mix ratios (code vs web vs math vs books), sampling strategy, tokenizer, masking strategy |
| **Stability** | initialization, loss scaling for mixed precision, FP16 vs BF16, random seed |
| **Inference** (not training, but still knobs) | temperature, top-k, top-p, max tokens, repetition penalty, stop tokens, beam width |

Good hyperparameters can rescue a weak setup, and bad ones can ruin a good
model. I saw this for real when **MARS looked worse than AdamW until I tuned
its learning rate**, and then they tied
([02·B](../02-moe-optimizers-decoding/#b-optimizers)).

## How it all connects

Prompting improves outputs without training. Scaling laws and Chinchilla say
how to spend training compute. Hyperparameters are the knobs that decide
whether any of it actually works.
