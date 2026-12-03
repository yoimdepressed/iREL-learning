"""
scripts/benchmark.py — measure real training throughput on THIS GPU before committing to a 10 h run.

    python scripts/benchmark.py 1 [--steps 25]     # Part 1: tokens/s per FFN variant + estimated hours
    python scripts/benchmark.py 2 [--steps 25]     # Part 2: tokens/s per optimizer + estimated hours

Uses the real model size and random token batches (no dataset needed). Reports peak GPU memory too, so an
out-of-memory problem shows up now and not after 3 hours.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

from src.part1.model import Transformer, TransformerConfig
from src.utils import get_amp, get_device, make_param_groups

ap = argparse.ArgumentParser()
ap.add_argument("part", type=int)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--avg_len", type=int, default=100, help="Part 1: typical non-pad sequence length of a batch")
args = ap.parse_args()

cfg = yaml.safe_load(open(f"configs/part{args.part}.yaml", encoding="utf-8"))
mc, tc = cfg["model"], cfg["training"]
device = get_device()
amp_ctx, scaler = get_amp(device)
vocab = cfg["tokenizer"]["vocab_size"]


def bench(variant: int, opt_name: str, seq_len: int, batch: int):
    torch.manual_seed(0)
    config = TransformerConfig(d_model=mc["d_model"], n_heads=mc["n_heads"], n_layers=mc["n_layers"], n_ctx=mc["n_ctx"],
                               d_ff=mc["d_ff"], vocab_size=vocab, dropout=mc["dropout"], moe_variant=variant)
    model = Transformer(config).to(device).train()
    if opt_name == "adamw_torch":      # only used to time Part 1 (torch.optim is allowed there)
        opt = torch.optim.AdamW(make_param_groups(model, 0.1), lr=1e-4)
    else:
        from src.part2.optimizers import get_optimizer
        opt = get_optimizer(opt_name, model, cfg)
    x = torch.randint(5, vocab, (batch, seq_len), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(args.steps + 3):
        if i == 3:                                   # 3 warm-up steps are not timed
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        with amp_ctx():
            _, loss = model(x, targets=x)
            aux = model.aux_loss()
            if aux is not None:
                loss = loss + config.aux_loss_coef * aux
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    tps = args.steps * batch * seq_len / (time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    del model, opt
    return tps, mem


if args.part == 1:
    target = tc["num_tokens_target"]
    names = {1: "dense-mlp", 2: "moe top-1", 3: "moe top-2", 4: "shared+routed", 5: "moe same-active"}
    total_h = 0.0
    print(f"Part 1: batch {tc['batch_size']} x {args.avg_len} tokens, budget {target / 1e6:.0f}M tokens per variant")
    for v in range(1, 6):
        tps, mem = bench(v, "adamw_torch", args.avg_len, tc["batch_size"])
        h = target / tps / 3600
        total_h += h
        print(f"  V{v} {names[v]:16s} {tps:9,.0f} tok/s | peak mem {mem:5.1f} GB | ~{h:4.1f} h for {target / 1e6:.0f}M tokens")
    print(f"  => all 5 variants: ~{total_h:.1f} h of training (+ ~10 min eval each). "
          f"Peak memory also has to fit sequences of length {cfg['dataset']['max_length']}.")
    tps, mem = bench(3, "adamw_torch", cfg["dataset"]["max_length"] - 1, tc["batch_size"])
    print(f"  worst-case batch (length {cfg['dataset']['max_length'] - 1}): peak mem {mem:.1f} GB (OK if well below the GPU size)")
else:
    names = ["adamw", "mars", "lion", "muon", "sophia"]
    n_ctx, bs = mc["n_ctx"], tc["batch_size"]
    print(f"Part 2: batch {bs} x {n_ctx} tokens; hours below are per 100M tokens (your corpus size is printed at the start of training)")
    total_h = 0.0
    for n in names:
        tps, mem = bench(1, n, n_ctx, bs)
        h = 100e6 / tps / 3600
        total_h += h
        print(f"  {n:7s} {tps:9,.0f} tok/s | peak mem {mem:5.1f} GB | ~{h:4.1f} h per 100M tokens")
    print(f"  => all 5 optimizers: ~{total_h:.1f} h per 100M tokens of corpus (Sophia's extra Hessian pass adds ~10%)")
