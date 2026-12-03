"""
src/part1/evaluate.py — Evaluation for Part 1 (MoE variants).

Loads a saved checkpoint and, on the TEST split of the dataset, computes
  * perplexity of the English target given the Vi / Ja source (overall and per source language)
  * BLEU (sacrebleu, greedy decoding) for Vi->En, Ja->En and pooled
  * expert-usage heatmaps (rows = input language, columns = experts) for the MoE variants
"""

import os
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.part1.dataset import SRC_LANGS, build_datasets, make_loader
from src.part1.model import MoE, Transformer, TransformerConfig, count_active_params
from src.part1.tokenizer import get_eos_id, get_pad_id, load_tokenizer
from src.utils import (compute_bleu, compute_perplexity, get_amp, get_device, greedy_generate, load_json,
                       plot_expert_heatmap, print_param_count, save_json, set_seed)


VARIANT_NAMES = {
    1: "dense-mlp",
    2: "moe-4experts-top1",
    3: "moe-4experts-top2",
    4: "moe-1shared-3routed",
    5: "moe-same-active-params",
}


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(model: Transformer, step: int, path: str, **extra):
    """Model-only checkpoint (no optimizer state -> 3x smaller, enough for evaluation / upload to the Hub)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"step": step, "model_state": model.state_dict(), "config": asdict(model.config), **extra}, path)
    print(f"[ckpt] Saved checkpoint to {path}")


def load_checkpoint(path: str, device):
    """Load model from a checkpoint file written by save_checkpoint."""
    ckpt = torch.load(path, map_location=device)
    config = TransformerConfig(**ckpt["config"])
    model = Transformer(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[ckpt] Loaded checkpoint from {path} (step {ckpt.get('step')})")
    return model, config


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_nll(model, loader, device, amp_ctx=None, max_batches=None) -> dict:
    """
    Mean negative log-likelihood (nats / token) over a loader, split in
      tgt_*   : English target tokens only (incl. EOS)   -> the translation perplexity
      all_*   : every real token (source + target)
      tgt_<lang>_* : target NLL separately for each source language
    """
    model.eval()
    amp_ctx = amp_ctx or (lambda: nullcontext())
    tot = {"tgt": [0.0, 0], "all": [0.0, 0]}
    per_lang = {l: [0.0, 0] for l in range(len(SRC_LANGS))}
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x, mask = batch["input_ids"].to(device), batch["token_mask"].to(device)
        lab_all, lab_tgt = batch["labels_all"].to(device), batch["labels_tgt"].to(device)
        lang = batch["lang"].to(device)
        with amp_ctx():
            logits, _ = model(x, token_mask=mask)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), lab_all.reshape(-1),
                              ignore_index=-100, reduction="none").view_as(lab_all)
        is_tgt = lab_tgt != -100
        tot["all"][0] += nll.sum().item(); tot["all"][1] += (lab_all != -100).sum().item()
        tot["tgt"][0] += (nll * is_tgt).sum().item(); tot["tgt"][1] += is_tgt.sum().item()
        for l in per_lang:
            sel = (lang == l).unsqueeze(1) & is_tgt
            per_lang[l][0] += (nll * sel).sum().item(); per_lang[l][1] += sel.sum().item()

    out = {"tgt_loss": tot["tgt"][0] / max(tot["tgt"][1], 1), "all_loss": tot["all"][0] / max(tot["all"][1], 1),
           "tgt_tokens": tot["tgt"][1]}
    for l, (s, n) in per_lang.items():
        out[f"tgt_loss_{SRC_LANGS[l]}"] = s / max(n, 1) if n else float("nan")
    return out


# ---------------------------------------------------------------------------
# BLEU
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_bleu(model, tokenizer, ds, device, lang_idx: int, n_samples: int, max_new_tokens: int,
                  amp_ctx=None, batch_size: int = 64):
    """
    Greedy-decode the English translation of the first `n_samples` test sentences of one source language
    and score them (sacrebleu corpus BLEU) against the real English sentence.
    Sentences whose prompt does not leave room for `max_new_tokens`, or whose reference is longer than
    `max_new_tokens`, are skipped so that no hypothesis/reference is cut off artificially.
    """
    n_ctx = model.config.n_ctx
    eos, pad = get_eos_id(tokenizer), get_pad_id(tokenizer)
    idxs = []
    for i in np.nonzero(ds.lang_idx == lang_idx)[0]:
        tgt_len = ds.offsets[i + 1] - ds.offsets[i] - ds.prefix_len[i]
        if ds.prefix_len[i] + max_new_tokens <= n_ctx and tgt_len <= max_new_tokens:
            idxs.append(int(i))
        if len(idxs) >= n_samples:
            break

    prompts = [ds.prompt_ids(i) for i in idxs]
    outs = greedy_generate(model, prompts, max_new_tokens, eos, pad, n_ctx, device,
                           batch_size=batch_size, amp_ctx=amp_ctx)
    hyps = [tokenizer.decode(o).strip() for o in outs]
    refs = [ds.en_text[i] for i in idxs]
    srcs = [ds.src_text[i] for i in idxs]
    return compute_bleu(hyps, refs), list(zip(srcs, hyps, refs))


# ---------------------------------------------------------------------------
# Expert usage per input language
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_expert_usage(model, ds, tokenizer, device, config: dict, amp_ctx=None) -> dict:
    """
    For each source language run test sentences through the model and count which routed expert each REAL token
    (padding excluded) was sent to. Returns {lang: array (n_moe_layers, n_routed_experts)} of fractions per layer.
    """
    model.eval()
    amp_ctx = amp_ctx or (lambda: nullcontext())
    n_batches = config.get("eval", {}).get("usage_batches", 50)
    bs = config.get("eval", {}).get("batch_size", 32)
    model.set_usage_tracking(True)
    usage = {}
    for li, lang in enumerate(SRC_LANGS):
        model.reset_expert_usage()
        sub = Subset(ds, np.nonzero(ds.lang_idx == li)[0].tolist())
        loader = make_loader(sub, tokenizer, bs, shuffle=False)
        for bi, batch in enumerate(loader):
            if bi >= n_batches:
                break
            with amp_ctx():
                model(batch["input_ids"].to(device), token_mask=batch["token_mask"].to(device))
        counts = torch.stack([v.float() for _, v in sorted(model.get_expert_usage().items())]).cpu().numpy()
        usage[lang] = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    model.set_usage_tracking(False)
    model.reset_expert_usage()
    return usage


def plot_layer_heatmaps(usage: dict, title: str, save_path: str):
    """One small (language x expert) heatmap per MoE layer."""
    langs = list(usage)
    n_layers, n_exp = usage[langs[0]].shape
    fig, axes = plt.subplots(1, n_layers, figsize=(2.4 * n_layers + 1, 1.2 + 0.5 * len(langs) + 0.6), squeeze=False)
    vmax = max(u.max() for u in usage.values())
    for l in range(n_layers):
        ax = axes[0, l]
        mat = np.stack([usage[g][l] for g in langs])
        im = ax.imshow(mat, vmin=0, vmax=vmax, cmap="Blues", aspect="auto")
        ax.set_xticks(range(n_exp)); ax.set_xticklabels([f"E{e}" for e in range(n_exp)], fontsize=7)
        ax.set_yticks(range(len(langs))); ax.set_yticklabels(langs if l == 0 else [], fontsize=8)
        ax.set_title(f"layer {l}", fontsize=8)
        for i in range(len(langs)):
            for j in range(n_exp):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"[plot] Saved to {save_path}")


# ---------------------------------------------------------------------------
# Full evaluation of one variant
# ---------------------------------------------------------------------------

def evaluate_variant(variant: int, config: dict, ckpt: str = "best"):
    """Full evaluation for one variant on the test split: perplexity, BLEU, expert heatmaps."""
    set_seed(42)
    device = get_device()
    amp_ctx, _ = get_amp(device)
    out_cfg = config.get("output", {})
    assets_dir = out_cfg.get("assets_dir", "assets")
    os.makedirs(assets_dir, exist_ok=True)

    tokenizer = load_tokenizer(config.get("tokenizer", {}).get("path", "assets/tokenizer.json"))

    if ckpt in ("best", "final"):
        ckpt_path = os.path.join(out_cfg.get("ckpt_dir", "assets"), f"ckpt_v{variant}_{ckpt}.pt")
    else:
        ckpt_path = ckpt
    if not os.path.exists(ckpt_path):
        print(f"[eval] Checkpoint not found: {ckpt_path}. Skipping.")
        return

    model, model_config = load_checkpoint(ckpt_path, device)
    print_param_count(model, label=f"Variant {variant} ({VARIANT_NAMES[variant]})")
    ev = config.get("eval", {})

    test_ds = build_datasets(tokenizer, config, names=("test",))["test"]
    loader = make_loader(test_ds, tokenizer, ev.get("batch_size", 32), shuffle=False)

    # --- Perplexity (English target given the source) ---
    nll = evaluate_nll(model, loader, device, amp_ctx)
    ppl = compute_perplexity(nll["tgt_loss"])
    print(f"[v{variant}] test target loss={nll['tgt_loss']:.4f} | ppl={ppl:.2f} "
          f"| vi ppl={compute_perplexity(nll['tgt_loss_vi']):.2f} | ja ppl={compute_perplexity(nll['tgt_loss_ja']):.2f}")

    # --- BLEU (greedy) ---
    n_bleu, max_new = ev.get("bleu_per_lang", 500), ev.get("max_new_tokens", 100)
    bleu, samples = {}, {}
    for li, lang in enumerate(SRC_LANGS):
        bleu[lang], samples[lang] = evaluate_bleu(model, tokenizer, test_ds, device, li, n_bleu, max_new, amp_ctx,
                                                  batch_size=ev.get("batch_size", 32) * 2)
        print(f"[v{variant}] BLEU {lang}->en = {bleu[lang]:.2f}  ({len(samples[lang])} sentences)")
    pooled = compute_bleu([h for l in SRC_LANGS for _, h, _ in samples[l]], [r for l in SRC_LANGS for _, _, r in samples[l]])
    print(f"[v{variant}] BLEU pooled = {pooled:.2f}")
    with open(os.path.join(assets_dir, f"part1_samples_v{variant}.txt"), "w", encoding="utf-8") as f:
        for lang in SRC_LANGS:
            for src, hyp, ref in samples[lang][:15]:
                f.write(f"[{lang}] SRC: {src}\n     HYP: {hyp}\n     REF: {ref}\n\n")

    results = {
        "variant": variant, "name": VARIANT_NAMES[variant], "ckpt": os.path.basename(ckpt_path),
        "params_total": sum(p.numel() for p in model.parameters()), "params_active": count_active_params(model),
        "test_loss": nll["tgt_loss"], "test_ppl": ppl,
        "test_ppl_vi": compute_perplexity(nll["tgt_loss_vi"]), "test_ppl_ja": compute_perplexity(nll["tgt_loss_ja"]),
        "test_loss_full_seq": nll["all_loss"],
        "bleu": pooled, "bleu_vi": bleu["vi"], "bleu_ja": bleu["ja"],
    }

    # --- Expert heatmaps (MoE variants only) ---
    if model_config.use_moe:
        usage = compute_expert_usage(model, test_ds, tokenizer, device, config, amp_ctx)
        matrix = np.stack([usage[l].mean(axis=0) for l in SRC_LANGS])        # mean over layers: (lang, expert)
        n_routed = matrix.shape[1]
        plot_expert_heatmap(
            matrix, row_labels=[f"{l}->en" for l in SRC_LANGS],
            title=f"Expert usage (avg over layers) — V{variant} {VARIANT_NAMES[variant]}",
            save_path=os.path.join(assets_dir, f"expert_heatmap_v{variant}.png"),
            col_labels=[f"E{e}" for e in range(n_routed)])
        plot_layer_heatmaps(usage, f"Expert usage per layer — V{variant} {VARIANT_NAMES[variant]}",
                            os.path.join(assets_dir, f"expert_heatmap_layers_v{variant}.png"))
        results["expert_usage"] = {l: usage[l].tolist() for l in SRC_LANGS}        # [layer][expert]
        # how differently do vi / ja use the experts? (total-variation distance, 0 = identical, 1 = disjoint)
        results["usage_tv_distance_per_layer"] = (0.5 * np.abs(usage["vi"] - usage["ja"]).sum(axis=1)).tolist()
        results["usage_max_share_per_layer"] = np.maximum(usage["vi"], usage["ja"]).max(axis=1).tolist()

    all_res = load_json(os.path.join(assets_dir, "part1_results.json"), default=[])
    all_res = [r for r in all_res if r.get("variant") != variant] + [results]
    save_json(all_res, os.path.join(assets_dir, "part1_results.json"))
    print(f"[eval] Results saved to {os.path.join(assets_dir, 'part1_results.json')}")
    return results
