"""
scripts/sanity_checks.py — correctness checks of the core logic of all three parts (CPU only, ~1 min)

    uv run python scripts/sanity_checks.py

  * Part 2: our AdamW against torch.optim.AdamW (used ONLY here, as a reference), Lion against a hand-computed step,
    Newton-Schulz against the exact U V^T, and every optimizer must fit a tiny language model
  * Part 1: parameter counts of the 5 FFN variants at the real config, MoE output against a per-token reference,
    the router must receive a gradient
  * Part 3: top-k / top-p keep the right candidate set and renormalise it
Every line prints PASS or FAIL; the exit code is the number of failures.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.part1.model import MoE, Transformer, TransformerConfig, count_active_params
from src.part2.optimizers import AdamW, Lion, get_optimizer, newton_schulz
from src.part3.decoding import _sample_topk, _sample_topp

FAILS = []


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def tiny(variant=1, **kw):
    return Transformer(TransformerConfig(d_model=32, n_heads=2, n_layers=2, n_ctx=32, d_ff=64, vocab_size=50,
                                         dropout=0.0, moe_variant=variant, **kw))


# ---------------------------------------------------------------- Part 2
torch.manual_seed(0)
p1 = nn.Parameter(torch.randn(20, 30))
p2 = nn.Parameter(p1.detach().clone())
ours = AdamW([p1], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
ref = torch.optim.AdamW([p2], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)   # reference only
for _ in range(50):
    g = torch.randn_like(p1)
    p1.grad, p2.grad = g.clone(), g.clone()
    ours.step(); ref.step()
diff = (p1 - p2).abs().max().item()
check(diff < 1e-6, f"AdamW == torch.optim.AdamW after 50 steps (max |diff| {diff:.1e})")

p = nn.Parameter(torch.randn(5))
p0, g = p.detach().clone(), torch.randn(5)
p.grad = g
Lion([p], lr=0.1, betas=(0.9, 0.99), weight_decay=0.5).step()
check(torch.allclose(p.detach(), p0 * (1 - 0.1 * 0.5) - 0.1 * torch.sign(g)), "Lion first step == hand-computed step")

G = torch.randn(256, 64)
X = newton_schulz(G, 5)
sv = torch.linalg.svdvals(X)
U, _, Vh = torch.linalg.svd(G, full_matrices=False)
check(0.6 < sv.min() and sv.max() < 1.3, f"Newton-Schulz singular values in [{sv.min():.2f}, {sv.max():.2f}]")
check(F.cosine_similarity(X.flatten(), (U @ Vh).flatten(), dim=0) > 0.95, "Newton-Schulz output ~ U V^T")

cfg = {"optimizers": {"adamw": {"lr": 3e-3}, "mars": {"lr": 3e-3}, "lion": {"lr": 3e-3, "weight_decay": 0.0},
                      "muon": {"lr": 0.02, "adam_lr": 3e-3},
                      "sophia": {"lr": 3e-3, "weight_decay": 0.0, "hessian_update_interval": 5}}}
data = torch.randint(0, 50, (16, 33))
x, y = data[:, :-1], data[:, 1:]
for name in cfg["optimizers"]:
    torch.manual_seed(1)
    model = tiny()
    opt = get_optimizer(name, model, cfg)
    start = model(x, targets=y)[1].item()
    for step in range(1, 301):
        opt.zero_grad()
        model(x, targets=y)[1].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if getattr(opt, "needs_hessian", False) and step % opt.hessian_update_interval == 0:
            opt.zero_grad()
            logits, _ = model(x)
            y_hat = torch.distributions.Categorical(logits=logits).sample()
            F.cross_entropy(logits.reshape(-1, 50), y_hat.reshape(-1)).backward()
            opt.update_hessian(bs=x.numel())
    end = model(x, targets=y)[1].item()
    check(end < 0.5, f"{name}: fits a tiny LM, loss {start:.2f} -> {end:.3f}")

# ---------------------------------------------------------------- Part 1
expected = {1: (35418112, 35418112), 2: (35439616, 25984000), 3: (35439616, 29135872),
            4: (35436544, 29132800), 5: (48034816, 35433472)}          # = assets/part1_results.json
for v, (tot, act) in expected.items():
    m = Transformer(TransformerConfig(d_model=512, n_heads=8, n_layers=6, n_ctx=256, d_ff=2048, vocab_size=32000,
                                      moe_variant=v))
    got = (sum(q.numel() for q in m.parameters()), count_active_params(m))
    check(got == (tot, act), f"V{v}: {got[0]:,} total / {got[1]:,} active parameters")

torch.manual_seed(3)
h = torch.randn(2, 8, 32)
flat = h.reshape(-1, 32)
for v in (2, 3, 4, 5):
    ffn = tiny(v).blocks[0].ffn.eval()
    probs = F.softmax(ffn.router.gate(flat), -1)
    w, idx = probs.topk(ffn.top_k, -1)
    if ffn.top_k > 1:
        w = w / w.sum(-1, keepdim=True)
    expect = torch.stack([sum(w[i, j] * ffn.routed_experts[int(idx[i, j])](t) for j in range(ffn.top_k))
                          + sum(s(t) for s in ffn.shared_experts) for i, t in enumerate(flat)])
    check(torch.allclose(ffn(h).reshape(-1, 32), expect, atol=1e-5), f"V{v}: MoE output == per-token reference")

    model = tiny(v)
    ids = torch.randint(0, 50, (4, 16))
    loss = model(ids, targets=ids)[1] + 0.01 * model.aux_loss()
    loss.backward()
    grad = model.blocks[0].ffn.router.gate.weight.grad
    check(grad is not None and grad.abs().sum() > 0, f"V{v}: the router receives a gradient")
check(isinstance(tiny(4).blocks[0].ffn, MoE) and len(tiny(4).blocks[0].ffn.routed_experts) == 3,
      "V4: 1 shared + 3 routed experts")

# ---------------------------------------------------------------- Part 3
logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
for name, fn, keep, p0 in (("top-p 0.8", lambda: _sample_topp(logits, 0.8, 1.0), {0, 1}, 0.5 / 0.8),
                           ("top-p 0.81", lambda: _sample_topp(logits, 0.81, 1.0), {0, 1, 2}, 0.5 / 0.95),
                           ("top-k 2", lambda: _sample_topk(logits, 2, 1.0), {0, 1}, 0.5 / 0.8)):
    torch.manual_seed(0)
    s = torch.cat([fn() for _ in range(20000)])
    frac = (s == 0).float().mean().item()
    check(set(s.tolist()) == keep and abs(frac - p0) < 0.02,
          f"{name}: keeps {sorted(keep)}, P(token 0) = {frac:.3f} (expected {p0:.3f})")

print(f"\n{len(FAILS)} failure(s)")
sys.exit(len(FAILS))
