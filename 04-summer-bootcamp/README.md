# 04 · Summer Bootcamp Notes

Before the semester started, the iREL summer bootcamp got me going. Seniors
took us through the basics, LLM training, agents, a bit of systems design, and
how to actually run jobs on the ADA GPU cluster. These are my notes from it,
cleaned up a bit. Chronologically this is where everything in the repo
started.

| # | Topic | What's covered |
|---|---|---|
| 1 | [Neural network basics](01-neural-network-basics.md) | layers, activations, softmax vs argmax, forward/backprop, entropy and cross-entropy, CNNs, RNNs, vanishing/exploding gradients |
| 2 | [Transformers, first pass](02-transformers-first-pass.md) | why RNNs weren't enough, Q/K/V, multi-head attention, encoder/decoder, masking, cross-attention |
| 3 | [LLM training and fine-tuning](03-llm-training-and-finetuning.md) | pretraining, SFT, full FT vs PEFT, LoRA, QLoRA, DoRA, chat templates, RLHF, DPO, GRPO, Hugging Face, Unsloth |
| 4 | [Prompting, scaling laws and hyperparameters](04-prompting-scaling-hyperparams.md) | zero/few-shot, CoT, ReAct, scaling laws, Chinchilla, every kind of hyperparameter |
| 5 | [Agents and MCP](05-agents-and-mcp.md) | MCP, agents = LLM + harness, frameworks vs runtimes, LangGraph, CrewAI, HITL, MOYA |
| 6 | [Microservices](06-microservices.md) | scaling, cohesion and coupling, how many services, sagas |
| 7 | [Using the ADA cluster](07-ada-cluster.md) | logging in, SLURM, interactive vs batch jobs, storage, environments, etiquette |

Some of this got covered properly later. The Transformer, tokenization,
attention and optimizer parts are in much more depth in
[00-concepts](../00-concepts/), and I built a lot of it in
[01](../01-transformers-from-scratch/) and [02](../02-moe-optimizers-decoding/).
