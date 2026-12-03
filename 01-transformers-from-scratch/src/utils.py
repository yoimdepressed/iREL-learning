"""
utils.py — Module 8: Evaluation Metrics + Greedy Decoding + Plots
===================================================================
Implements all metrics required by the assignment:

  bit_level_accuracy   — % of exact bit matches (binary output)
  sequence_accuracy    — % of perfectly reconstructed sequences
  levenshtein_distance — edit distance between predicted and target
  compute_bleu         — n-gram BLEU score  (C1-C4 only)
  compute_rouge        — ROUGE-1/2/L        (C1-C4 only)

Plus:
  greedy_decode        — generate output token-by-token (no beam search)
  evaluate_model       — run full eval on a DataLoader, return all metrics
  plot_results         — bar charts and loss curves for the report
"""

import os
import math
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard metric libraries (you know how they work — just not building from scratch)
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer


# ---------------------------------------------------------------------------
# 1. Bit-Level Accuracy
# ---------------------------------------------------------------------------

def bit_level_accuracy(predictions: List[str], targets: List[str]) -> float:
    """
    Percentage of individual bits (characters) that match exactly.

    For binary sequences: treats each character as a bit.
    For text: treats each character as a unit.

    Parameters
    ----------
    predictions : list of predicted strings
    targets     : list of ground-truth strings

    Returns
    -------
    accuracy in [0, 1]
    """
    total_bits, correct_bits = 0, 0
    for pred, tgt in zip(predictions, targets):
        # Convert to bytes, ignoring encoding errors
        pred_bytes = pred.encode('utf-8', errors='ignore')
        tgt_bytes = tgt.encode('utf-8', errors='ignore')
        
        # Convert bytes to a string of '0' and '1'
        pred_bits = ''.join(f'{b:08b}' for b in pred_bytes)
        tgt_bits = ''.join(f'{b:08b}' for b in tgt_bytes)
        
        min_len = min(len(pred_bits), len(tgt_bits))
        for p, t in zip(pred_bits[:min_len], tgt_bits[:min_len]):
            correct_bits += int(p == t)
            
        total_bits += max(len(pred_bits), len(tgt_bits))
        
    return correct_bits / max(total_bits, 1)


# ---------------------------------------------------------------------------
# 2. Sequence Accuracy
# ---------------------------------------------------------------------------

def sequence_accuracy(predictions: List[str], targets: List[str]) -> float:
    """
    Percentage of sequences that are perfectly reconstructed (exact match).

    Returns
    -------
    accuracy in [0, 1]
    """
    assert len(predictions) == len(targets)
    exact = sum(1 for p, t in zip(predictions, targets) if p.strip() == t.strip())
    return exact / len(targets)


# ---------------------------------------------------------------------------
# 3. Levenshtein Distance
# ---------------------------------------------------------------------------

def levenshtein_distance(pred: str, target: str) -> int:
    """
    Minimum edit distance (insertions + deletions + substitutions).
    Implemented from scratch using dynamic programming.

    Time:  O(|pred| × |target|)
    Space: O(|target|)  (only keep two rows)
    """
    m, n = len(pred), len(target)
    # dp[j] = edit distance between pred[:i] and target[:j]
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            if pred[i - 1] == target[j - 1]:
                curr[j] = prev[j - 1]              # no edit needed
            else:
                curr[j] = 1 + min(
                    prev[j],       # deletion
                    curr[j - 1],   # insertion
                    prev[j - 1],   # substitution
                )
        prev = curr
    return prev[n]


def avg_levenshtein(predictions: List[str], targets: List[str]) -> float:
    """Average Levenshtein distance over a list of prediction-target pairs."""
    dists = [levenshtein_distance(p, t) for p, t in zip(predictions, targets)]
    return sum(dists) / len(dists)


# ---------------------------------------------------------------------------
# 4. BLEU Score  (C1–C4 tokenised output only)
# ---------------------------------------------------------------------------

def compute_bleu(predictions: List[str], targets: List[str]) -> Dict[str, float]:
    """
    Corpus-level BLEU-1 through BLEU-4 using NLTK.

    Parameters
    ----------
    predictions : list of predicted strings (space-tokenised)
    targets     : list of reference strings

    Returns
    -------
    {'bleu1': ..., 'bleu2': ..., 'bleu3': ..., 'bleu4': ...}
    """
    # NLTK corpus_bleu expects [[ref_tokens], ...] and [hyp_tokens, ...]
    references   = [[tgt.split()] for tgt in targets]
    hypotheses   = [pred.split()  for pred in predictions]
    smooth        = SmoothingFunction().method1

    scores = {}
    for n in range(1, 5):
        weights = tuple(1.0 / n if i < n else 0.0 for i in range(4))
        scores[f'bleu{n}'] = corpus_bleu(
            references, hypotheses, weights=weights, smoothing_function=smooth
        )
    return scores


# ---------------------------------------------------------------------------
# 5. ROUGE Scores  (C1–C4 only)
# ---------------------------------------------------------------------------

def compute_rouge(predictions: List[str], targets: List[str]) -> Dict[str, float]:
    """
    ROUGE-1, ROUGE-2, ROUGE-L (F1 scores).

    Returns
    -------
    {'rouge1': ..., 'rouge2': ..., 'rougeL': ...}
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    agg = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    for pred, tgt in zip(predictions, targets):
        scores = scorer.score(tgt, pred)
        for key in agg:
            agg[key] += scores[key].fmeasure
    n = len(predictions)
    return {k: v / n for k, v in agg.items()}


# ---------------------------------------------------------------------------
# 6. Greedy Decoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_decode(
    model:      nn.Module,
    src:        torch.Tensor,    # (1, T_src) — single sample
    enc_mask:   torch.Tensor,    # (1, 1, 1, T_src)
    bos_id:     int,
    eos_id:     int,
    pad_id:     int,
    max_len:    int = 256,
    device:     torch.device = None,
    is_blt:     bool = False,
) -> List[int]:
    """
    Generate output token-by-token using greedy decoding (argmax at each step).

    As required by the assignment: "generate your numbers using greedy decoding
    so results are consistent across models."

    Algorithm:
        1. Encode source once → enc_out
        2. Start with [BOS]
        3. At each step: feed current sequence → take argmax of last logit
        4. Append predicted token → repeat until EOS or max_len
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    src      = src.to(device)
    enc_mask = enc_mask.to(device)

    # For BLT, encode the full source; forward pass handles patches internally
    # For standard model, we use the encoder directly
    if is_blt:
        # BLT doesn't expose encoder/decoder separately — use full forward iteratively
        dec_input = torch.tensor([[bos_id]], dtype=torch.long, device=device)
        generated = []
        for _ in range(max_len):
            logits = model(src, dec_input)   # (1, T_cur, V)
            next_token = logits[:, -1, :].argmax(dim=-1).item()
            if next_token == eos_id:
                break                        # do NOT emit EOS, matching the
                                             # non-BLT branch below
            generated.append(next_token)
            dec_input = torch.cat([
                dec_input,
                torch.tensor([[next_token]], dtype=torch.long, device=device)
            ], dim=1)
        return generated

    else:
        # Standard Seq2SeqTransformer: encode once, decode step-by-step
        enc_out = model.encoder(src, enc_mask)   # (1, T_src, D)

        dec_input = torch.tensor([[bos_id]], dtype=torch.long, device=device)
        generated = []

        for step in range(max_len):
            T = dec_input.shape[1]
            # Causal mask for current decoder length
            dec_mask = torch.tril(
                torch.ones(T, T, dtype=torch.bool, device=device)
            ).unsqueeze(0).unsqueeze(0)   # (1,1,T,T)

            dec_out = model.decoder(dec_input, enc_out, dec_mask, enc_mask)
            logits  = model.output_proj(dec_out[:, -1, :])  # (1, V)
            next_tok = logits.argmax(dim=-1).item()

            if next_tok == eos_id:
                break
            generated.append(next_tok)
            dec_input = torch.cat([
                dec_input,
                torch.tensor([[next_tok]], dtype=torch.long, device=device)
            ], dim=1)

        return generated


# ---------------------------------------------------------------------------
# 7. Full model evaluation on a DataLoader
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model(
    model:          nn.Module,
    loader,                          # DataLoader
    device:         torch.device,
    plain_tokenizer = None,          # BPETokenizer — for decoding (C1-C4)
    bos_id:         int  = None,
    eos_id:         int  = None,
    pad_id:         int  = None,
    enc_pad_id:     int  = None,     # encoder pad id (differs from pad_id in C5)
    max_decode_len: int  = 256,
    is_blt:         bool = False,
    config:         str  = 'C1',
    max_samples:    int  = 500,      # evaluate on at most this many samples
) -> Dict[str, float]:
    """
    Run greedy decoding on the test set and compute all metrics.

    Returns
    -------
    dict with keys: bit_acc, seq_acc, avg_levenshtein,
                    bleu1..4 (C1-C4 only), rouge1/2/L (C1-C4 only)
    """
    model.eval()

    if enc_pad_id is None:
        enc_pad_id = pad_id

    all_preds:   List[str] = []
    all_targets: List[str] = []
    n_samples = 0

    for batch in loader:
        enc_inputs = batch['encoder_input']
        labels     = batch['labels']
        B = enc_inputs.shape[0]

        for i in range(B):
            if n_samples >= max_samples:
                break

            src      = enc_inputs[i:i+1].to(device)
            enc_mask = (src != enc_pad_id).unsqueeze(1).unsqueeze(2).to(device)

            # Greedy decode
            pred_ids = greedy_decode(
                model, src, enc_mask,
                bos_id=bos_id, eos_id=eos_id, pad_id=pad_id,
                max_len=max_decode_len, is_blt=is_blt,
            )

            # Target IDs (strip padding and -100)
            tgt_ids = [t for t in labels[i].tolist() if t not in (-100, pad_id)]

            # Decode IDs to strings
            if is_blt:
                # Byte-level: 0-255 are real bytes; 256/257/258 are specials.
                # Decoding as latin-1 is lossless for arbitrary byte values, so
                # a wrong high byte is counted as wrong rather than silently
                # deleted (the old `0 <= t <= 127` filter deleted them, which
                # made a garbage prediction look like an EMPTY prediction and
                # drove bit_acc to ~0 regardless of what the model produced).
                pred_str = bytes(t for t in pred_ids if 0 <= t <= 255).decode('latin-1')
                tgt_str  = bytes(t for t in tgt_ids  if 0 <= t <= 255).decode('latin-1')
            else:
                pred_str = plain_tokenizer.decode(pred_ids)
                tgt_str  = plain_tokenizer.decode(tgt_ids)

            all_preds.append(pred_str)
            all_targets.append(tgt_str)
            n_samples += 1

        if n_samples >= max_samples:
            break

    # Compute metrics
    results: Dict[str, float] = {}
    results['bit_acc']          = bit_level_accuracy(all_preds, all_targets)
    results['seq_acc']          = sequence_accuracy(all_preds, all_targets)
    results['avg_levenshtein']  = avg_levenshtein(all_preds, all_targets)

    # BLEU + ROUGE only for tokenised configs (C1-C4)
    if config != 'C5':
        bleu = compute_bleu(all_preds, all_targets)
        results.update(bleu)
        rouge = compute_rouge(all_preds, all_targets)
        results.update(rouge)

    return results, all_preds, all_targets


# ---------------------------------------------------------------------------
# 8. Plotting
# ---------------------------------------------------------------------------

def plot_metric_comparison(
    results_dict: Dict[str, Dict[str, float]],
    metric:       str,
    save_path:    str,
    title:        str = None,
):
    """
    Bar chart comparing a single metric across all 5 configs.

    Parameters
    ----------
    results_dict : {'C1': {'bit_acc': 0.9, ...}, 'C2': {...}, ...}
    metric       : key to plot (e.g. 'bit_acc', 'seq_acc')
    save_path    : where to save the PNG
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        print("matplotlib not available — skipping plot")
        return

    configs = sorted(results_dict.keys())
    values  = [results_dict[c].get(metric, 0.0) for c in configs]
    colors  = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(configs, values, color=colors, width=0.5, edgecolor='white', linewidth=1.2)

    ax.set_xlabel('Configuration', fontsize=12)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.set_title(title or f'{metric} across configurations', fontsize=13, fontweight='bold')
    ax.set_ylim(0, max(values) * 1.15 if values else 1)
    ax.spines[['top', 'right']].set_visible(False)

    # Annotate bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Plot saved → {save_path}")


def plot_loss_curves(
    train_losses: List[float],
    val_losses:   List[float],
    config:       str,
    save_path:    str,
):
    """Line plot of train/val loss over epochs."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        return

    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_losses, label='Train', marker='o', markersize=4)
    ax.plot(epochs, val_losses,   label='Val',   marker='s', markersize=4)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title(f'Loss Curves — {config}', fontweight='bold')
    ax.legend(); ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Plot saved → {save_path}")


def print_results_table(results_dict: Dict[str, Dict[str, float]]):
    """Pretty-print a comparison table for all configs."""
    configs = sorted(results_dict.keys())
    metrics = ['bit_acc', 'seq_acc', 'avg_levenshtein', 'bleu4', 'rouge1', 'rougeL']

    col_w = 14
    header = f"{'Metric':<20}" + ''.join(f"{c:>{col_w}}" for c in configs)
    print("\n" + "="*len(header))
    print(header)
    print("="*len(header))

    for m in metrics:
        row = f"{m:<20}"
        for c in configs:
            val = results_dict.get(c, {}).get(m, None)
            if val is None:
                row += f"{'N/A':>{col_w}}"
            else:
                row += f"{val:>{col_w}.4f}"
        print(row)
    print("="*len(header))


# ---------------------------------------------------------------------------
# Sanity check  (python src/utils.py)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 55)
    print("Module 8: Metrics Sanity Check")
    print("=" * 55)

    preds   = ["hello world",    "the cat sat",  "foo bar baz"]
    targets = ["hello world",    "the cat sat on the mat", "foo bar"]

    # Bit-level accuracy
    ba = bit_level_accuracy(preds, targets)
    print(f"\n[1] bit_level_accuracy  : {ba:.4f}")
    assert ba > 0.5, "Expected >50% bit accuracy on similar strings"
    print("  ✅ PASS")

    # Sequence accuracy
    sa = sequence_accuracy(preds, targets)
    print(f"\n[2] sequence_accuracy   : {sa:.4f}  (1/3 exact = 0.333)")
    assert abs(sa - 1/3) < 0.01
    print("  ✅ PASS")

    # Levenshtein
    cases = [("kitten", "sitting", 3), ("", "abc", 3), ("abc", "abc", 0)]
    print(f"\n[3] levenshtein_distance:")
    for p, t, expected in cases:
        d = levenshtein_distance(p, t)
        ok = d == expected
        print(f"  '{p}' → '{t}'  dist={d}  expected={expected}  {'✅' if ok else '❌'}")
        assert ok

    avg_lev = avg_levenshtein(preds, targets)
    print(f"  avg_levenshtein({preds[0]!r}...): {avg_lev:.2f}")
    print("  ✅ PASS")

    # BLEU
    bleu = compute_bleu(preds, targets)
    print(f"\n[4] BLEU scores : {bleu}")
    assert 0 <= bleu['bleu1'] <= 1
    print("  ✅ PASS")

    # ROUGE
    rouge = compute_rouge(preds, targets)
    print(f"\n[5] ROUGE scores: {rouge}")
    assert 0 <= rouge['rouge1'] <= 1
    print("  ✅ PASS")

    # Table
    dummy_results = {
        'C1': {'bit_acc': 0.92, 'seq_acc': 0.45, 'avg_levenshtein': 3.2,
               'bleu4': 0.61, 'rouge1': 0.88, 'rougeL': 0.85},
        'C2': {'bit_acc': 0.93, 'seq_acc': 0.47, 'avg_levenshtein': 2.9,
               'bleu4': 0.63, 'rouge1': 0.89, 'rougeL': 0.86},
        'C5': {'bit_acc': 0.88, 'seq_acc': 0.41, 'avg_levenshtein': 5.1},
    }
    print_results_table(dummy_results)
    print("✅ All metric checks passed!")
