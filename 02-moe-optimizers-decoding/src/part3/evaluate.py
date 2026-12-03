"""
src/part3/evaluate.py — Evaluation harness for Part 3 decoding strategies.

Loads ROCStories, generates with each strategy, computes perplexity & accuracy,
saves raw generations.

Task layout: each ROCStories story has 5 sentences. The model gets the first
`prompt_sentences` (default 2) as the prompt and must write the rest.

Metrics reported per configuration
----------------------------------
gen_ppl      perplexity of the model's OWN generated continuation, conditioned on the prompt and
             measured with the plain (un-truncated, temperature 1) model distribution.
             (greedy/beam -> low, sampling -> higher: it shows how "safe" each strategy is)
ref_ppl      perplexity of the HUMAN reference continuation (same for every strategy; a constant
             baseline of how well the model predicts real text)
accuracy     token-overlap F1 between generation and reference (SQuAD style, bag of lowercase words)
             -> primary "accuracy"; BLEU (sacrebleu) is reported next to it.
             Why F1: a story has no single correct continuation, exact match would be ~0 always;
             F1 gives partial credit for sharing content words.
distinct_1/2 fraction of unique uni/bi-grams over all generations  (diversity)
rep_rate     mean fraction of repeated 4-grams inside a generation (degeneration / looping)
time         wall-clock seconds (GPU-synchronised) for the whole split and per sample
"""

import gzip
import json
import math
import os
import re
import time
from collections import Counter

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.part3.decoding import generate_ids, load_model
from src.utils import Logger, compute_bleu, find_split, get_device, load_json, save_json, set_seed


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _split_sentences(text: str):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def get_story_parts(row: dict, n_prompt: int = 2):
    """Return (prompt_text, reference_text) or None. Works for sentence1..5 columns or a single text column."""
    if all(f"sentence{i}" in row for i in range(1, 6)):
        sents = [str(row[f"sentence{i}"]).strip() for i in range(1, 6)]
    else:
        text = next((row[c] for c in ("story", "text", "content", "storytext") if c in row and row[c]), None)
        if text is None:
            return None
        sents = _split_sentences(text)
    if len(sents) <= n_prompt:
        return None
    return " ".join(sents[:n_prompt]), " ".join(sents[n_prompt:])


def load_stories(ds_cfg: dict):
    from datasets import load_dataset
    ds = load_dataset(ds_cfg["name"])
    split = find_split(ds, ds_cfg.get("split", "test"))
    if split is None:
        name = list(ds.keys())[0]
        print(f"[data] split '{ds_cfg.get('split')}' not found -> using '{name}'")
        split = ds[name]
    stories = []
    for row in split:
        parts = get_story_parts(row, ds_cfg.get("prompt_sentences", 2))
        if parts:
            stories.append(parts)
        if len(stories) >= ds_cfg.get("max_samples", 1000):
            break
    print(f"[data] {len(stories)} stories (>= {ds_cfg.get('min_samples', 1000)} required)")
    return stories


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

@torch.no_grad()
def sequence_nll(model, prompt_ids: torch.Tensor, completion_ids: torch.Tensor, device):
    """
    Sum of -log p(completion | prompt) under the plain model, and the number of completion tokens.
    prompt_ids: (1, T_prompt); completion_ids: (1, T_completion)
    """
    if completion_ids.numel() == 0:
        return 0.0, 0
    full = torch.cat([prompt_ids, completion_ids], dim=1).to(device)
    T = prompt_ids.shape[1]
    logits = model(input_ids=full).logits[0].float()                  # (T+C, V)
    logp = F.log_softmax(logits[T - 1:-1], dim=-1)                    # predictions for the completion
    tgt = completion_ids[0].to(device)
    nll = -logp[torch.arange(len(tgt), device=device), tgt].sum()
    return float(nll), int(len(tgt))


def compute_sequence_perplexity(model, tokenizer, prompt_ids, completion_ids, device) -> float:
    """Perplexity of one completion given its prompt (kept for API compatibility with the template)."""
    nll, n = sequence_nll(model, prompt_ids, completion_ids, device)
    return math.exp(nll / n) if n else float("nan")


# ---------------------------------------------------------------------------
# "Accuracy" and diversity metrics
# ---------------------------------------------------------------------------

def _words(s: str):
    return re.findall(r"\w+", s.lower())


def compute_generation_accuracy(hypotheses: list, references: list, tokenizer=None) -> float:
    """
    Mean token-overlap F1 between hypothesis and reference (bag of lowercase words).
    F1 = 2PR/(P+R), P = |overlap|/|hyp|, R = |overlap|/|ref|  (SQuAD-style). Range 0..1.
    """
    scores = []
    for h, r in zip(hypotheses, references):
        hw, rw = Counter(_words(h)), Counter(_words(r))
        overlap = sum((hw & rw).values())
        if overlap == 0:
            scores.append(0.0)
            continue
        p, rec = overlap / sum(hw.values()), overlap / sum(rw.values())
        scores.append(2 * p * rec / (p + rec))
    return sum(scores) / max(len(scores), 1)


def distinct_n(texts: list, n: int) -> float:
    total, uniq = 0, set()
    for t in texts:
        w = _words(t)
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        total += len(grams)
        uniq.update(grams)
    return len(uniq) / max(total, 1)


def repetition_rate(token_lists: list, n: int = 4) -> float:
    rates = []
    for toks in token_lists:
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        if grams:
            rates.append(1 - len(set(grams)) / len(grams))
    return sum(rates) / max(len(rates), 1)


# ---------------------------------------------------------------------------
# Run list
# ---------------------------------------------------------------------------

def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def build_runs(config: dict) -> list:
    """Expand configs/part3.yaml `strategies` into a flat list of runs (one per generation setting)."""
    s = config["strategies"]
    runs = [{"strategy": "greedy", "label": "greedy"}]
    for k in _as_list(s["topk"]["k"]):
        for t in _as_list(s["topk"].get("temperature", 1.0)):
            runs.append({"strategy": "topk", "k": k, "temperature": t,
                         "label": f"topk_k{k}" + ("" if t == 1.0 else f"_t{t}")})
    for p in _as_list(s["topp"]["p"]):
        for t in _as_list(s["topp"].get("temperature", 1.0)):
            runs.append({"strategy": "topp", "p": p, "temperature": t,
                         "label": f"topp_p{p}" + ("" if t == 1.0 else f"_t{t}")})
    for w in _as_list(s["beam"]["widths"]):
        runs.append({"strategy": "beam", "beam_width": w, "label": f"beam_w{w}"})
    return runs


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate(strategy: str, config: dict, k: int = None, p: float = None, beam_width: int = None,
             temperature: float = None, label: str = None, bundle=None, stories=None):
    """
    Run ONE decoding configuration on ROCStories and save results.

    Args:
        strategy:   "greedy", "topk", "topp", "beam"   (or "all" -> every run of the config grid)
        config:     Loaded from configs/part3.yaml.
        k, p, beam_width, temperature: override the first value listed in the config.
        bundle:     optional (model, tokenizer) to avoid reloading when looping over runs.
    """
    if strategy == "all":
        return run_all(config)

    device = get_device()
    gen_cfg, out_cfg = config["generation"], config["output"]
    sc = config["strategies"]
    k = k if k is not None else _as_list(sc["topk"]["k"])[0]
    p = p if p is not None else _as_list(sc["topp"]["p"])[0]
    beam_width = beam_width if beam_width is not None else _as_list(sc["beam"]["widths"])[0]
    temperature = temperature if temperature is not None else 1.0
    if label is None:
        label = {"greedy": "greedy", "topk": f"topk_k{k}", "topp": f"topp_p{p}",
                 "beam": f"beam_w{beam_width}"}[strategy]
        if strategy in ("topk", "topp") and temperature != 1.0:
            label += f"_t{temperature}"

    model, tokenizer = bundle if bundle is not None else load_model(config["model"]["name"], device,
                                                                    config["model"].get("revision", "main"))
    stories = stories if stories is not None else load_stories(config["dataset"])
    seed = config.get("seed", 42)

    os.makedirs(out_cfg["generations_dir"], exist_ok=True)
    os.makedirs(out_cfg["samples_dir"], exist_ok=True)

    wcfg = config.get("wandb", {})
    logger = Logger(project=wcfg.get("project", "anlp-a2-part3"), entity=wcfg.get("entity"),
                    name=f"decoding-{label}", enabled=wcfg.get("enabled", True), tags=["part3", strategy],
                    config={"strategy": strategy, "k": k, "p": p, "beam_width": beam_width,
                            "temperature": temperature, **gen_cfg})

    hyps, refs, hyp_tok, records = [], [], [], []
    gen_nll = ref_nll = 0.0
    gen_n = ref_n = 0
    times = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for i, (prompt_text, ref_text) in enumerate(tqdm(stories, desc=f"[{label}]")):
        prompt_ids = tokenizer(prompt_text, return_tensors="pt", truncation=True,
                               max_length=gen_cfg["prompt_length"]).input_ids.to(device)
        ref_ids = tokenizer(ref_text, return_tensors="pt", truncation=True,
                            max_length=gen_cfg["max_new_tokens"]).input_ids.to(device)

        torch.manual_seed(seed + i)                       # reproducible sampling, independent of run order
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = generate_ids(model, tokenizer, prompt_ids, strategy=strategy,
                               max_new_tokens=gen_cfg["max_new_tokens"], device=device,
                               k=k, p=p, beam_width=beam_width, temperature=temperature)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        times.append(elapsed)

        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        g_nll, g_n = sequence_nll(model, prompt_ids, torch.tensor([gen_ids], device=device), device) \
            if gen_ids else (0.0, 0)
        r_nll, r_n = sequence_nll(model, prompt_ids, ref_ids, device)
        gen_nll += g_nll; gen_n += g_n; ref_nll += r_nll; ref_n += r_n

        hyps.append(text); refs.append(ref_text); hyp_tok.append(gen_ids)
        records.append({"idx": i, "prompt": prompt_text, "generated": text, "reference": ref_text,
                        "n_gen_tokens": len(gen_ids),
                        "gen_ppl": math.exp(g_nll / g_n) if g_n else None, "time_s": round(elapsed, 4)})

    results = {
        "label": label, "strategy": strategy,
        "params": {"k": k if strategy == "topk" else None, "p": p if strategy == "topp" else None,
                   "beam_width": beam_width if strategy == "beam" else None,
                   "temperature": temperature if strategy in ("topk", "topp") else None},
        "n_samples": len(hyps),
        "gen_ppl": math.exp(gen_nll / max(gen_n, 1)),
        "ref_ppl": math.exp(ref_nll / max(ref_n, 1)),
        "accuracy_token_f1": compute_generation_accuracy(hyps, refs, tokenizer),
        "bleu": compute_bleu(hyps, refs),
        "distinct_1": distinct_n(hyps, 1), "distinct_2": distinct_n(hyps, 2),
        "rep_rate_4gram": repetition_rate(hyp_tok, 4),
        "avg_gen_tokens": sum(len(t) for t in hyp_tok) / max(len(hyp_tok), 1),
        "total_time_s": sum(times), "avg_time_per_sample_s": sum(times) / max(len(times), 1),
        "peak_gpu_mem_MB": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
    }
    print(f"\n[{label}] gen_ppl={results['gen_ppl']:.2f} | ref_ppl={results['ref_ppl']:.2f} | "
          f"F1={results['accuracy_token_f1']:.4f} | BLEU={results['bleu']:.2f} | "
          f"distinct-2={results['distinct_2']:.3f} | rep4={results['rep_rate_4gram']:.3f} | "
          f"{results['avg_time_per_sample_s']:.3f}s/sample")

    # ---- raw generations (FULL: gzip jsonl in outputs/, upload to HF; small text sample in assets/) ----
    gen_file = os.path.join(out_cfg["generations_dir"], f"{label}.jsonl.gz")
    with gzip.open(gen_file, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_cfg["samples_dir"], f"{label}.txt"), "w", encoding="utf-8") as f:
        for r in records[: out_cfg.get("n_sample_lines", 15)]:
            f.write(f"=== Sample {r['idx']} ===\nPROMPT:    {r['prompt']}\nGENERATED: {r['generated']}\n"
                    f"REFERENCE: {r['reference']}\nGEN_PPL:   {r['gen_ppl']} | TIME: {r['time_s']}s\n\n")

    # ---- results file: upsert by label so re-running never duplicates ----
    all_results = load_json(out_cfg["results_file"], default=[])
    all_results = [r for r in all_results if r["label"] != label] + [results]
    save_json(all_results, out_cfg["results_file"])

    logger.log({key: val for key, val in results.items() if isinstance(val, (int, float))})
    logger.finish()
    print(f"[eval] raw generations -> {gen_file}\n[eval] results -> {out_cfg['results_file']}")
    return results


def run_all(config: dict):
    """Every configuration in the grid, loading the model and data only once."""
    device = get_device()
    set_seed(config.get("seed", 42))
    bundle = load_model(config["model"]["name"], device, config["model"].get("revision", "main"))
    stories = load_stories(config["dataset"])
    out = []
    for run in build_runs(config):
        kw = {x: run[x] for x in ("k", "p", "beam_width", "temperature") if x in run}
        out.append(evaluate(run["strategy"], config, label=run["label"], bundle=bundle,
                            stories=stories, **kw))
    return out