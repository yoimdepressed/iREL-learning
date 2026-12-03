"""
src/part2/plot.py — Training-dynamics plots for Part 2 (optimizer comparison).

Reads <assets_dir>/part2_results.json (written during training at every 0.1x checkpoint) and produces:
  - part2_val_loss.png   (validation loss vs dataset fraction, all optimizers)
  - part2_bleu.png       (test BLEU vs dataset fraction)
  - part2_summary.md     (table at 0.1x ... 1.0x)
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils import load_json


OPTIMIZER_LABELS = {
    "adamw":            "AdamW (Cat. 1)",
    "mars":             "MARS (Cat. 2)",
    "variance_reduced": "MARS (Cat. 2)",
    "lion":             "Lion (Cat. 3)",
    "memory_efficient": "Lion (Cat. 3)",
    "muon":             "Muon (Cat. 4)",
    "matrix_based":     "Muon (Cat. 4)",
    "sophia":           "Sophia-G (Bonus)",
}


def plot_part2(config: dict):
    """Load all optimizer training curves and plot them together."""
    adir = config.get("output", {}).get("assets_dir", "assets")
    allres = {k: v for k, v in load_json(os.path.join(adir, "part2_results.json"), default={}).items() if v}
    results = {k: v for k, v in allres.items() if "__" not in k}          # the main runs
    sweeps = {k: v for k, v in allres.items() if "__" in k}               # hyper-parameter sweep runs (optimizer__tag)

    if not results and not sweeps:
        print("[plot] No results found. Train all optimizers first.")
        print("  uv run python main.py --part 2 --optimizer <name>")
        return
    if not results:
        print("[plot] no base runs in this results file -> only the sweep plot is produced")

    os.makedirs(adir, exist_ok=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for key, ylabel, title, fname in (
            ("val_loss", "Validation loss (nats/token)", "Optimizer comparison — validation loss vs data seen", "part2_val_loss.png"),
            ("bleu", "Test BLEU", "Optimizer comparison — test BLEU vs data seen", "part2_bleu.png")):
        fig, ax = plt.subplots(figsize=(8, 5))
        for color, (opt_name, curve) in zip(colors, sorted(results.items())):
            ax.plot([pt["dataset_fraction"] for pt in curve], [pt[key] for pt in curve], "o-",
                    label=OPTIMIZER_LABELS.get(opt_name, opt_name), color=color)
        ax.set_xlabel("Dataset fraction consumed (x)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(adir, fname), dpi=130)
        plt.close()
        print(f"[plot] Saved {os.path.join(adir, fname)}")

    # ---- Summary table ------------------------------------------------------
    lines = ["| optimizer | final val loss | final val PPL | final test BLEU | best val loss |",
             "|---|---:|---:|---:|---:|"]
    for opt_name, curve in sorted(results.items()):
        last = curve[-1]
        lines.append(f"| {OPTIMIZER_LABELS.get(opt_name, opt_name)} | {last['val_loss']:.4f} | {last['val_ppl']:.2f} | "
                     f"{last['bleu']:.2f} | {min(p['val_loss'] for p in curve):.4f} |")
    with open(os.path.join(adir, "part2_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


    # ---- Hyper-parameter sweep (separate figure + table): base run + every "optimizer__tag" run ----------------
    if sweeps:
        opts = sorted({k.split("__")[0] for k in sweeps})
        fig, axes = plt.subplots(1, len(opts), figsize=(4.6 * len(opts), 4), squeeze=False)
        # a run that diverged stops early: its last row is NOT a 1.0x result, so say where it stopped
        rows = ["| run | last eval at | last val loss | last val PPL | last test BLEU |", "|---|---:|---:|---:|---:|"]
        for ax, o in zip(axes[0], opts):
            runs = {**({o: results[o]} if o in results else {}), **{k: v for k, v in sweeps.items() if k.split("__")[0] == o}}
            for name, curve in sorted(runs.items()):
                label = "base" if name == o else name.split("__")[1]
                ax.plot([p["dataset_fraction"] for p in curve], [p["val_loss"] for p in curve], "o-", ms=3, label=label)
                frac = curve[-1]["dataset_fraction"]
                where = f"{frac:.1f}x" + ("" if frac >= 0.999 else " (diverged)")
                rows.append(f"| {name} | {where} | {curve[-1]['val_loss']:.4f} | {curve[-1]['val_ppl']:.2f} | "
                            f"{curve[-1]['bleu']:.2f} |")
            ax.set_title(OPTIMIZER_LABELS.get(o, o), fontsize=10)
            ax.set_xlabel("dataset fraction (x)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        axes[0][0].set_ylabel("validation loss")
        plt.tight_layout()
        plt.savefig(os.path.join(adir, "part2_sweep.png"), dpi=130)
        plt.close()
        with open(os.path.join(adir, "part2_sweep_summary.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")
        print(f"[plot] Saved {os.path.join(adir, 'part2_sweep.png')}")
        print("\n".join(rows))
