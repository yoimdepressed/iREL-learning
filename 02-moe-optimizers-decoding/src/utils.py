"""
src/utils.py — Shared utility functions for all three parts.

Contents
--------
- reproducibility / device helpers
- perplexity + BLEU
- mixed precision helper (bf16 if the GPU supports it, else fp16 + GradScaler)
- LR schedule written by hand (warmup + cosine) -> works with ANY optimizer and
  does NOT use torch.optim.lr_scheduler (important for Part 2)
- weight-decay parameter groups
- batched greedy generation for OUR OWN decoder-only Transformer
- dataset column auto-detection helpers
- plotting helpers
- Hugging Face upload helper (works for plain torch checkpoints)
"""

import json
import math
import os
import random
from contextlib import nullcontext

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")  # non-interactive backend (safe for Kaggle / servers)
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------------------
# Reproducibility / device
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return GPU if available, else CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[device] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[device] No GPU found, using CPU")
    return device


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_perplexity(loss: float) -> float:
    """Convert (mean) cross-entropy loss in nats to perplexity."""
    return math.exp(min(float(loss), 50.0))  # clamp to avoid overflow


def compute_bleu(hypotheses: list, references: list) -> float:
    """
    Corpus-level BLEU (0-100) with sacrebleu.
    hypotheses: list[str]; references: list[str] (one reference per hypothesis).
    """
    import sacrebleu
    if len(hypotheses) == 0:
        return 0.0
    return sacrebleu.corpus_bleu(hypotheses, [references]).score


# ---------------------------------------------------------------------------
# Mixed precision
# ---------------------------------------------------------------------------

def get_amp(device: torch.device, enabled: bool = True):
    """
    Returns (autocast_factory, scaler).

    * bf16 GPUs (Ampere+): autocast bf16, no scaler needed.
    * older GPUs (T4, 2080 Ti, P100): autocast fp16 + GradScaler.
    * CPU: no autocast.

    Usage:
        amp_ctx, scaler = get_amp(device)
        with amp_ctx():
            loss = model(...)
        scaler.scale(loss).backward() ...
    """
    if device.type != "cuda" or not enabled:
        return (lambda: nullcontext()), _NoOpScaler()
    # including_emulation=False: a T4 / 2080 Ti can *emulate* bf16 (slow) -> use native fp16 + GradScaler there
    if torch.cuda.is_bf16_supported(including_emulation=False):
        dtype, use_scaler = torch.bfloat16, False
    else:
        dtype, use_scaler = torch.float16, True
    print(f"[amp] autocast dtype={dtype} | grad scaler={'on' if use_scaler else 'off'}")
    scaler = torch.amp.GradScaler("cuda") if use_scaler else _NoOpScaler()
    return (lambda: torch.autocast(device_type="cuda", dtype=dtype)), scaler


class _NoOpScaler:
    """Same interface as GradScaler, does nothing (used for bf16 / CPU)."""

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        pass

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass

    def get_scale(self):
        return 1.0


# ---------------------------------------------------------------------------
# Learning-rate schedule (hand-written, optimizer-agnostic)
# ---------------------------------------------------------------------------

def lr_scale(progress: float, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    """
    Multiplier in (0, 1] for the base LR.
      progress    : fraction of the token budget consumed, in [0, 1]
      warmup_frac : fraction of the budget used for linear warm-up
      min_ratio   : final LR = min_ratio * base LR (cosine decay)
    """
    progress = min(max(progress, 0.0), 1.0)
    if progress < warmup_frac:
        return max(progress / max(warmup_frac, 1e-8), 1e-3)
    t = (progress - warmup_frac) / max(1.0 - warmup_frac, 1e-8)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def set_lr(optimizer, scale: float):
    """Scale every param-group's LR relative to its own base LR."""
    for group in optimizer.param_groups:
        if "base_lr" not in group:
            group["base_lr"] = group["lr"]
        group["lr"] = group["base_lr"] * scale


def make_param_groups(model: torch.nn.Module, weight_decay: float, extra: dict = None):
    """
    Two groups: matrices (dim >= 2) get weight decay, vectors (LayerNorm, biases) do not.
    Embeddings are 2-D so they decay too (standard GPT practice with tied weights).
    `extra` is merged into both groups (e.g. {"use_muon": False}).
    """
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    extra = extra or {}
    return [
        {"params": decay, "weight_decay": weight_decay, **extra},
        {"params": no_decay, "weight_decay": 0.0, **extra},
    ]


# ---------------------------------------------------------------------------
# Batched greedy generation for our own Transformer (Parts 1 & 2)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_generate(model, prompts, max_new_tokens, eos_id, pad_id, n_ctx, device,
                    batch_size: int = 64, amp_ctx=None):
    """
    Greedy decoding for a batch of prompts of DIFFERENT lengths.

    Trick: prompts are RIGHT-padded. Because attention is causal, pad tokens that
    come after a real token can never influence it, so every row is processed
    exactly as if it were alone. At each step row i reads the logits at its own
    last real position and writes the new token right after it.

    prompts : list[list[int]]
    eos_id  : int or None (None -> never stop early, always generate max_new_tokens)
    returns : list[list[int]] generated ids (EOS removed), same order as `prompts`
    """
    model.eval()
    amp_ctx = amp_ctx or (lambda: nullcontext())
    results = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # group similar lengths

    for start in range(0, len(order), batch_size):
        idxs = order[start:start + batch_size]
        batch = [prompts[i] for i in idxs]
        B = len(batch)
        lens = torch.tensor([len(p) for p in batch], device=device)
        max_total = min(n_ctx, int(lens.max().item()) + max_new_tokens)

        seq = torch.full((B, max_total), pad_id, dtype=torch.long, device=device)
        for b, p in enumerate(batch):
            p = p[:max_total]
            seq[b, :len(p)] = torch.tensor(p, dtype=torch.long, device=device)
        cur = lens.clamp(max=max_total).clone()
        limit = torch.clamp(lens + max_new_tokens, max=max_total)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        ar = torch.arange(B, device=device)

        for _ in range(max_new_tokens):
            active = (~done) & (cur < limit)
            if not active.any():
                break
            T = int(cur[active].max().item())
            gather = (cur - 1).clamp(min=0, max=T - 1)
            with amp_ctx():
                logits, _ = model(seq[:, :T], gather_positions=gather)  # (B, 1, V)
            nxt = logits[:, 0, :].float().argmax(dim=-1)
            rows = active.nonzero(as_tuple=True)[0]
            seq[rows, cur[rows]] = nxt[rows]
            if eos_id is not None:
                done[rows] |= (nxt[rows] == eos_id)
            cur[rows] += 1

        for b, i in enumerate(idxs):
            out = seq[b, int(lens[b].item()):int(cur[b].item())].tolist()
            if eos_id is not None and eos_id in out:
                out = out[:out.index(eos_id)]
            results[i] = out
    return results


# ---------------------------------------------------------------------------
# Dataset helpers (column auto-detection; the HF column names are not
# guaranteed, so we look at the schema instead of hard-coding)
# ---------------------------------------------------------------------------

def find_split(dataset_dict, *names):
    """Return the first split of a DatasetDict whose name is in `names` (or None)."""
    for n in names:
        if n in dataset_dict:
            return dataset_dict[n]
    return None


def pick_lang_columns(column_names, nested_key: str = None) -> dict:
    """Map {'en','vi','ja'} -> actual column names (case-insensitive, substring fallback)."""
    cols = {c.lower(): c for c in column_names}
    out = {}
    aliases = {
        "en": ["en", "english", "text_en", "en_text"],
        "vi": ["vi", "vietnamese", "text_vi", "vi_text"],
        "ja": ["ja", "japanese", "jp", "text_ja", "ja_text"],
    }
    for lang, names in aliases.items():
        for n in names:
            if n in cols:
                out[lang] = cols[n]
                break
        else:
            for lc, orig in cols.items():
                if lang in lc.replace("_", " ").split() or lc.endswith("_" + lang) or lc.startswith(lang + "_"):
                    out[lang] = orig
                    break
    missing = [l for l in ("en", "vi", "ja") if l not in out]
    if missing:
        raise ValueError(
            f"Could not find columns for {missing}. Dataset columns are: {list(column_names)}. "
            f"Set them explicitly under dataset.columns in the YAML config."
        )
    return out


def pick_text_column(column_names, preferred: str = None) -> str:
    """Pick the column that holds raw text in a pretraining corpus."""
    if preferred and preferred in column_names:
        return preferred
    for cand in ("text", "content", "document", "body", "story", "sentence"):
        if cand in column_names:
            return cand
    raise ValueError(
        f"Could not guess the text column from {list(column_names)}. "
        f"Set dataset.text_column in configs/part2.yaml."
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_loss_curves(steps, train_losses, val_losses, title="Loss Curves",
                     save_path="assets/loss_curve.png"):
    """Plot and save training/validation loss curves."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_losses, label="Train Loss")
    plt.plot(steps, val_losses, label="Val Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()
    print(f"[plot] Saved to {save_path}")


def plot_expert_heatmap(expert_counts, row_labels, title="Expert Activation Heatmap",
                        save_path="assets/expert_heatmap.png", col_labels=None):
    """
    Single heatmap: rows = languages, columns = experts.
    expert_counts: array (n_rows, n_experts) of fractions or counts.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    expert_counts = np.asarray(expert_counts)
    fig, ax = plt.subplots(figsize=(max(5, expert_counts.shape[1] * 1.2), 1.2 + 0.6 * len(row_labels)))
    im = ax.imshow(expert_counts, aspect="auto", cmap="Blues")
    ax.set_xticks(range(expert_counts.shape[1]))
    ax.set_xticklabels(col_labels or [f"E{i}" for i in range(expert_counts.shape[1])])
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(expert_counts.shape[0]):
        for j in range(expert_counts.shape[1]):
            ax.text(j, i, f"{expert_counts[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()
    print(f"[plot] Saved to {save_path}")


# ---------------------------------------------------------------------------
# Hugging Face Hub upload (plain files; our models are not HF PreTrainedModels)
# ---------------------------------------------------------------------------

def push_files_to_hub(repo_id: str, paths: list, commit_message: str = "Upload checkpoint",
                      private: bool = False, repo_type: str = "model"):
    """
    Upload local files/folders to a (public by default) HF repo.
    Run `uv run hf auth login` once before using this.

    repo_id : "your-username/anlp-a2-p1-dense"
    paths   : list of file or directory paths
    """
    from huggingface_hub import HfApi
    api = HfApi()
    # create_repo returns the FULL id "<user>/<name>"; every later call needs it (a bare name would be rejected)
    repo_id = api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True).repo_id
    for path in paths:
        if os.path.isdir(path):
            # keep the folder name in the repo instead of dumping its files at the repo root
            api.upload_folder(folder_path=path, path_in_repo=os.path.basename(os.path.normpath(path)),
                              repo_id=repo_id, repo_type=repo_type, commit_message=commit_message)
        else:
            api.upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path),
                            repo_id=repo_id, repo_type=repo_type, commit_message=commit_message)
    print(f"[hf] Done! https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}")
    return repo_id


# ---------------------------------------------------------------------------
# WandB wrapper that never crashes the training run
# ---------------------------------------------------------------------------

class Logger:
    """Thin wrapper over wandb: if wandb is disabled / not logged in, we just print."""

    def __init__(self, project, name, config, enabled=True, entity=None, tags=None, notes=None, run_id=None):
        self.run = None
        if enabled:
            try:
                import wandb
                # run_id + resume="allow": a restarted session continues the SAME WandB run
                self.run = wandb.init(project=project, entity=entity, name=name, config=config, tags=tags,
                                      notes=notes, id=run_id, resume="allow" if run_id else None)
            except Exception as e:  # not logged in, offline, ...
                print(f"[wandb] disabled ({type(e).__name__}: {e})")

    def log(self, data: dict, step: int = None):
        if self.run is not None:
            try:
                self.run.log(data, step=step)
            except Exception as e:   # a WandB hiccup must never kill a 10 h run
                print(f"[wandb] log failed ({type(e).__name__}: {str(e)[:100]})")

    def summary(self, data: dict):
        if self.run is not None:
            try:
                for k, v in data.items():
                    self.run.summary[k] = v
            except Exception as e:
                print(f"[wandb] summary failed ({type(e).__name__}: {str(e)[:100]})")

    @property
    def url(self):
        return getattr(self.run, "url", None)

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            except Exception as e:
                print(f"[wandb] finish failed ({type(e).__name__}: {str(e)[:100]})")


# ---------------------------------------------------------------------------
# Parameter counting / misc
# ---------------------------------------------------------------------------

def count_params(model: torch.nn.Module, only_trainable: bool = True) -> int:
    """Return total (or trainable) parameter count (shared/tied weights counted once)."""
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def print_param_count(model: torch.nn.Module, label: str = "Model"):
    total = count_params(model, only_trainable=False)
    trainable = count_params(model, only_trainable=True)
    print(f"[params] {label}: {total:,} total | {trainable:,} trainable")


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)