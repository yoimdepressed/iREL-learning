"""
src/part3/plot.py — Tables / figures for the Part 3 report.

Reads  assets/part3_results.json
Writes assets/part3_summary.md       (results table)
       assets/part3_beam_time.png    (time per sample + total time vs beam width, with linear fit)
       assets/part3_quality.png      (gen PPL / F1 / distinct-2 / repetition per strategy)
"""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils import load_json


def plot_part3(config: dict):
    res = load_json(config["output"]["results_file"], default=[])
    if not res:
        print("[plot] no results yet — run `--part 3 --strategy all` first")
        return
    adir = config["output"]["assets_dir"]

    # ---- table ----------------------------------------------------------------
    lines = ["| config | gen PPL | ref PPL | token-F1 | BLEU | distinct-1 | distinct-2 | 4-gram rep. | avg tokens | s/sample | total s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res:
        lines.append(f"| {r['label']} | {r['gen_ppl']:.2f} | {r['ref_ppl']:.2f} | {r['accuracy_token_f1']:.4f} | "
                     f"{r['bleu']:.2f} | {r['distinct_1']:.3f} | {r['distinct_2']:.3f} | {r['rep_rate_4gram']:.3f} | "
                     f"{r['avg_gen_tokens']:.1f} | {r['avg_time_per_sample_s']:.3f} | {r['total_time_s']:.0f} |")
    with open(os.path.join(adir, "part3_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- beam timing ------------------------------------------------------------
    beams = sorted([r for r in res if r["strategy"] == "beam"], key=lambda r: r["params"]["beam_width"])
    if len(beams) >= 2:
        w = np.array([r["params"]["beam_width"] for r in beams], dtype=float)
        t = np.array([r["avg_time_per_sample_s"] for r in beams])
        slope, intercept = np.polyfit(w, t, 1)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        ax[0].plot(w, t, "o-", label="measured")
        ax[0].plot(w, slope * w + intercept, "--", label=f"linear fit: {slope:.3f}*B + {intercept:.3f}")
        ax[0].set_xlabel("beam width B"); ax[0].set_ylabel("seconds / sample")
        ax[0].set_xticks(w); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[0].set_title("beam search latency")
        mem = [r.get("peak_gpu_mem_MB") or 0 for r in beams]
        ax[1].bar([str(int(x)) for x in w], mem)
        ax[1].set_xlabel("beam width B"); ax[1].set_ylabel("peak GPU memory (MB)")
        ax[1].set_title("beam search memory")
        plt.tight_layout()
        plt.savefig(os.path.join(adir, "part3_beam_time.png"), dpi=130)
        plt.close()
        print(f"[beam] time/sample vs width: {dict(zip(w.astype(int).tolist(), t.round(3).tolist()))} | slope={slope:.3f}s per beam")

    # ---- quality bars -------------------------------------------------------------
    labels = [r["label"] for r in res]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, key, title in zip(axes, ("gen_ppl", "accuracy_token_f1", "distinct_2", "rep_rate_4gram"),
                              ("PPL of own generation", "token F1 vs reference", "distinct-2", "4-gram repetition")):
        ax.bar(labels, [r[key] for r in res])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=60, labelsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(adir, "part3_quality.png"), dpi=130)
    plt.close()