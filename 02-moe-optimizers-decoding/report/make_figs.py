"""Builds the compact figures of the report from the saved result files in ../assets (no GPU, no model needed)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(F, exist_ok=True)
J = lambda n: json.load(open(os.path.join(A, n), encoding="utf-8"))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7})

# ---------------- Part 1: validation curves + test PPL / BLEU bars ----------------
names = {1: "V1 dense", 2: "V2 top-1", 3: "V3 top-2", 4: "V4 shared+routed", 5: "V5 same-active"}
R = {r["variant"]: r for r in J("part1_results.json")}
fig, ax = plt.subplots(1, 3, figsize=(10, 2.5), gridspec_kw={"width_ratios": [1.5, 1, 1]})
for v in range(1, 6):
    h = J(f"part1_history_v{v}.json")
    ax[0].plot([x["tokens_seen"] / 1e6 for x in h], [x["val_loss"] for x in h], label=names[v])
ax[0].set_xlabel("training tokens (M)"); ax[0].set_ylabel("val loss (English target)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_ylim(2.8, 4.6); ax[0].set_xlim(8, 30.5); ax[0].set_title("validation loss (zoomed to 8-30M tokens)")
cols = plt.cm.tab10(np.arange(5))
for a, key, t in ((ax[1], "test_ppl", "test perplexity (lower = better)"), (ax[2], "bleu", "test BLEU, pooled vi/ja (higher = better)")):
    vals = [R[v][key] for v in range(1, 6)]
    a.bar(range(5), vals, color=cols); a.set_xticks(range(5)); a.set_xticklabels([f"V{v}" for v in range(1, 6)])
    a.set_title(t)
    lo = min(vals); hi = max(vals); a.set_ylim(lo - (hi - lo) * .6, hi + (hi - lo) * .25)
    for i, x in enumerate(vals):
        a.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(F, "p1_main.png"), dpi=200); plt.close()

# ---------------- Part 1: expert usage (language x expert, averaged over layers) ----------------
fig, axes = plt.subplots(1, 4, figsize=(10, 1.9))
for a, v in zip(axes, (2, 3, 4, 5)):
    u = R[v]["expert_usage"]
    m = np.stack([np.mean(u["vi"], axis=0), np.mean(u["ja"], axis=0)])
    im = a.imshow(m, cmap="Blues", vmin=0.15, vmax=0.45, aspect="auto")
    a.set_xticks(range(m.shape[1])); a.set_xticklabels([f"E{e}" for e in range(m.shape[1])])
    a.set_yticks([0, 1]); a.set_yticklabels(["vi→en", "ja→en"] if v == 2 else ["", ""])
    for i in range(2):
        for j in range(m.shape[1]):
            a.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if m[i, j] > .33 else "black")
    a.set_title(names[v])
fig.colorbar(im, ax=axes, shrink=.9, pad=.01)
plt.savefig(os.path.join(F, "p1_usage.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---------------- Part 2: val loss + BLEU vs data fraction ----------------
P = J("part2_results.json")
lab = {"adamw": "AdamW", "mars": "MARS", "lion": "Lion", "muon": "Muon", "sophia": "Sophia-G (bonus)"}
fig, ax = plt.subplots(1, 2, figsize=(10, 2.6))
for k in lab:
    c = P[k]
    ax[0].plot([p["dataset_fraction"] for p in c], [p["val_loss"] for p in c], "o-", ms=3, label=lab[k])
    ax[1].plot([p["dataset_fraction"] for p in c], [p["bleu"] for p in c], "o-", ms=3, label=lab[k])
ax[0].set_ylabel("validation loss (nats/token)"); ax[1].set_ylabel("test BLEU (32-token continuations)")
for a in ax:
    a.set_xlabel("dataset fraction consumed (x)"); a.grid(alpha=.3)
ax[0].legend(); plt.tight_layout(); plt.savefig(os.path.join(F, "p2_main.png"), dpi=200); plt.close()

# ---------------- Part 3: quality bars + beam timing ----------------
S = J("part3_results.json")
order = ["greedy", "topk_k10", "topk_k50", "topp_p0.8", "topp_p0.95", "beam_w1", "beam_w2", "beam_w4"]
S = {s["label"]: s for s in S}
fig, ax = plt.subplots(1, 5, figsize=(10, 2.3), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1]})
short = ["greedy", "k10", "k50", "p.8", "p.95", "b1", "b2", "b4"]
for a, key, t in zip(ax[:4], ("gen_ppl", "accuracy_token_f1", "distinct_2", "rep_rate_4gram"),
                     ("PPL of own generation", "token F1 vs reference", "distinct-2", "4-gram repetition")):
    a.bar(range(8), [S[o][key] for o in order], color=["C0"] + ["C1"] * 2 + ["C2"] * 2 + ["C3"] * 3)
    a.set_xticks(range(8)); a.set_xticklabels(short, rotation=60); a.set_title(t)
beams = [1, 2, 4]; t = [S[f"beam_w{b}"]["avg_time_per_sample_s"] for b in beams]
sl, ic = np.polyfit(beams, t, 1)
ax[4].plot(beams, t, "o-", label="measured"); ax[4].plot(beams, sl * np.array(beams) + ic, "--", label=f"{sl:.2f}B+{ic:.2f}")
ax[4].set_xticks(beams); ax[4].set_xlabel("beam width B"); ax[4].set_ylabel("s / story"); ax[4].set_title("beam latency"); ax[4].legend()
plt.tight_layout(); plt.savefig(os.path.join(F, "p3_main.png"), dpi=200); plt.close()
print("figures written to", F)

# ---------------- Part 2: learning-rate sweep (2 x 3 panels) ----------------
lab2 = {"adamw": "AdamW", "mars": "MARS", "muon": "Muon", "lion": "Lion", "sophia": "Sophia-G (bonus)"}
fig, axes = plt.subplots(2, 3, figsize=(10, 4.4))
for a, o in zip(axes.ravel(), lab2):
    runs = {k: v for k, v in P.items() if k == o or k.startswith(o + "__")}
    for name in sorted(runs, key=lambda k: (k != o, k)):
        c = runs[name]
        lbl = "base" if name == o else name.split("__")[1].replace("lr", "lr ")
        a.plot([p["dataset_fraction"] for p in c], [p["val_loss"] for p in c], "o-", ms=3, label=lbl + (" (diverged)" if len(c) < 10 else ""))
    a.set_title(lab2[o]); a.grid(alpha=.3); a.legend(fontsize=6.5)
    a.set_xlabel("dataset fraction (x)"); a.set_ylabel("validation loss")
axes[1, 2].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(F, "p2_sweep.png"), dpi=200); plt.close()
print("sweep figure written")
