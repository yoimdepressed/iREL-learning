"""
src/part1/analysis.py — Comparison plots across the 5 FFN variants (Part 1).

Reads  <assets_dir>/part1_results.json  (written by --mode eval)
       <assets_dir>/part1_history_v*.json (validation curves written during training)
       <assets_dir>/expert_heatmap_v*.png
Writes <assets_dir>/part1_comparison.png    (test PPL and BLEU per variant)
       <assets_dir>/part1_val_curves.png    (validation loss vs training tokens, all variants)
       <assets_dir>/part1_expert_grid.png   (all expert heatmaps side by side)
       <assets_dir>/part1_summary.md        (results table)
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils import load_json


VARIANT_NAMES = {
    1: "dense-mlp",
    2: "moe-top1",
    3: "moe-top2",
    4: "shared+routed",
    5: "same-active",
}


def compare_variants(config: dict):
    """Load results for all variants and produce comparison plots + a markdown table."""
    adir = config.get("output", {}).get("assets_dir", "assets")
    results = load_json(os.path.join(adir, "part1_results.json"), default=[])

    if not results:
        print("[analysis] No results found. Run eval for each variant first.")
        print("  uv run python main.py --part 1 --variant N --mode eval")
        return

    os.makedirs(adir, exist_ok=True)
    results = sorted(results, key=lambda r: r.get("variant", 99))
    labels = [f"V{r['variant']}\n{VARIANT_NAMES.get(r['variant'], '')}" for r in results]
    ppls = [r.get("test_ppl", float("nan")) for r in results]
    bleus = [r.get("bleu", 0.0) for r in results]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))[:len(results)]

    # ---- Bar chart: PPL and BLEU -------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, vals, title, ylabel, off in ((axes[0], ppls, "Test perplexity of the English target (lower is better)", "Perplexity", 0.02),
                                         (axes[1], bleus, "Test BLEU, Vi/Ja -> En pooled (higher is better)", "BLEU", 0.02)):
        ax.bar(labels, vals, color=colors)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        top = max([v for v in vals if v == v] or [1])
        for i, v in enumerate(vals):
            ax.text(i, v + off * top, f"{v:.2f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(adir, "part1_comparison.png"), dpi=130)
    plt.close()
    print(f"[analysis] Saved {os.path.join(adir, 'part1_comparison.png')}")

    # ---- Validation curves (same x axis for every variant: tokens seen) --------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    drawn = False
    for color, r in zip(colors, results):
        hist = load_json(os.path.join(adir, f"part1_history_v{r['variant']}.json"), default=[])
        if hist:
            ax.plot([h["tokens_seen"] / 1e6 for h in hist], [h["val_loss"] for h in hist],
                    label=f"V{r['variant']} {VARIANT_NAMES.get(r['variant'], '')}", color=color)
            drawn = True
    if drawn:
        ax.set_xlabel("training tokens (M)")
        ax.set_ylabel("validation loss (English target, nats/token)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(adir, "part1_val_curves.png"), dpi=130)
        print(f"[analysis] Saved {os.path.join(adir, 'part1_val_curves.png')}")
    plt.close()

    # ---- Grid of expert heatmaps (if they exist) ---------------------------
    heatmap_files = [(v, os.path.join(adir, f"expert_heatmap_v{v}.png")) for v in range(2, 6)
                     if os.path.exists(os.path.join(adir, f"expert_heatmap_v{v}.png"))]
    if heatmap_files:
        from PIL import Image
        n = len(heatmap_files)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 3.5), squeeze=False)
        for ax, (v, path) in zip(axes[0], heatmap_files):
            ax.imshow(np.array(Image.open(path)))
            ax.set_title(f"Variant {v}: {VARIANT_NAMES.get(v, '')}", fontsize=9)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(adir, "part1_expert_grid.png"), dpi=130)
        plt.close()
        print(f"[analysis] Saved {os.path.join(adir, 'part1_expert_grid.png')}")

    # ---- Table ----------------------------------------------------------------
    lines = ["| variant | total params | active params | test PPL | PPL vi | PPL ja | BLEU | BLEU vi | BLEU ja |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| V{r['variant']} {VARIANT_NAMES.get(r['variant'], '')} | {r.get('params_total', 0):,} | "
                     f"{r.get('params_active', 0):,} | {r.get('test_ppl', float('nan')):.2f} | "
                     f"{r.get('test_ppl_vi', float('nan')):.2f} | {r.get('test_ppl_ja', float('nan')):.2f} | "
                     f"{r.get('bleu', 0.0):.2f} | {r.get('bleu_vi', 0.0):.2f} | {r.get('bleu_ja', 0.0):.2f} |")
    with open(os.path.join(adir, "part1_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
