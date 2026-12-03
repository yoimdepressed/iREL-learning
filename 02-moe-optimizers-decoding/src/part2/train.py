"""
src/part2/train.py — Training loop for Part 2 (optimizer comparison).

Same model architecture as Part 1 Variant 1 (dense MLP), trained from scratch on
browndw/human-ai-parallel-corpus with next-token prediction.

* The corpus is tokenised once into a single token stream and cut into n_ctx-token chunks.
  Documents are assigned to train / val / test by a hash of their id (all versions of one prompt, i.e. the
  doc_id part before '@', share a split) -> identical splits for every optimizer, no leakage.
* Training runs for exactly ONE pass over the training chunks ("1x the dataset"), the LR schedule
  (hand-written warm-up + cosine) is a function of this budget, and the model is evaluated every 0.1x:
  validation loss/perplexity + BLEU on the test split. No torch.optim.* is used except the Optimizer base class.
"""

import os
import traceback
import zlib
from array import array
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.part1.evaluate import save_checkpoint
from src.part1.model import Transformer, TransformerConfig
from src.part1.tokenizer import build_tokenizer, get_pad_id, load_tokenizer
from src.part1.dataset import epoch_batches
from src.part2.optimizers import ALIASES, get_optimizer
from src.persist import Checkpointer, Hub, OutOfTime, restore_rng, rng_state, safe_load, seconds_left
from src.utils import (Logger, compute_bleu, compute_perplexity, count_params, get_amp, get_device, greedy_generate,
                       load_json, lr_scale, save_json, set_lr, set_seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _split_of(doc_id: str) -> str:
    h = zlib.crc32(doc_id.split("@")[0].encode("utf-8")) % 100
    return "val" if h == 0 else "test" if h == 1 else "train"


class ChunkDataset(Dataset):
    """Non-overlapping windows of n_ctx tokens from a token stream; target = input shifted by one."""

    def __init__(self, stream: np.ndarray, n_ctx: int):
        self.stream, self.n_ctx = stream, n_ctx

    def __len__(self):
        return (len(self.stream) - 1) // self.n_ctx

    def chunk(self, i) -> np.ndarray:
        return self.stream[i * self.n_ctx: (i + 1) * self.n_ctx + 1]

    def __getitem__(self, i):
        c = torch.from_numpy(self.chunk(i).astype(np.int64))
        return c[:-1], c[1:]


def get_tokenizer(config: dict, ds, hub=None, fresh=False):
    path = config["tokenizer"]["path"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path) and hub is not None and not fresh:
        hub.pull("tokenizer_p2.json", path)             # a restarted session must use the identical tokenizer
    if os.path.exists(path):
        return load_tokenizer(path)
    n = config["tokenizer"].get("train_docs") or len(ds)
    order = np.random.RandomState(config["training"]["seed"]).permutation(len(ds))[:n]
    texts = ds.select(order.tolist())["text"]
    print(f"[tokenizer] training a new BPE tokenizer on {len(texts):,} documents of the Part 2 corpus")
    tok = build_tokenizer((t for t in texts if t), vocab_size=config["tokenizer"]["vocab_size"], save_path=path)
    if hub is not None:
        hub.push(path, "tokenizer_p2.json", squash=False)
    return tok


def build_corpus(tokenizer, ds, config: dict) -> dict:
    """Tokenise documents (in a seeded random order) into train / val / test token streams."""
    n_ctx, dcfg = config["model"]["n_ctx"], config["dataset"]
    cap = {"train": dcfg.get("max_train_tokens"),
           "val": (dcfg.get("max_val_chunks") or 500) * n_ctx + 1,
           "test": (dcfg.get("max_test_chunks") or 500) * n_ctx + 1}
    streams = {k: array("i") for k in cap}
    order = np.random.RandomState(config["training"]["seed"]).permutation(len(ds))
    step = 1000
    for a in tqdm(range(0, len(order), step), desc="[corpus] tokenising", mininterval=30):
        rows = ds.select(order[a:a + step].tolist())
        ids, texts = rows["doc_id"], rows["text"]
        for split in cap:
            if cap[split] is not None and len(streams[split]) >= cap[split]:
                continue
            docs = [t for d, t in zip(ids, texts) if t and t.strip() and _split_of(d) == split]
            if docs:
                for enc in tokenizer.encode_batch(docs):       # adds <bos> ... <eos> around every document
                    streams[split].extend(enc.ids)
        if all(cap[s] is not None and len(streams[s]) >= cap[s] for s in cap):
            break
    out = {}
    for split, arr in streams.items():
        a = np.frombuffer(arr, dtype=np.int32)
        out[split] = a[:cap[split]] if cap[split] is not None else a
        print(f"[corpus] {split}: {len(out[split]):,} tokens")
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device, amp_ctx, max_batches=None) -> float:
    """Mean next-token cross-entropy (nats/token) over a loader."""
    model.eval()
    total, n = 0.0, 0
    for bi, (x, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with amp_ctx():
            logits, _ = model(x)
        total += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
        n += y.numel()
    return total / max(n, 1)


@torch.no_grad()
def evaluate_bleu(model, tokenizer, test_ds: ChunkDataset, device, amp_ctx, prompt_len, gen_len, n_samples):
    """
    BLEU of the greedy continuation of `prompt_len` test tokens against the true next `gen_len` tokens
    (both decoded to text), over the first `n_samples` test chunks.
    """
    n = min(n_samples, len(test_ds))
    prompts = [test_ds.chunk(i)[:prompt_len].tolist() for i in range(n)]
    refs = [tokenizer.decode(test_ds.chunk(i)[prompt_len:prompt_len + gen_len].tolist()) for i in range(n)]
    outs = greedy_generate(model, prompts, gen_len, None, get_pad_id(tokenizer), model.config.n_ctx, device,
                           batch_size=64, amp_ctx=amp_ctx)
    return compute_bleu([tokenizer.decode(o) for o in outs], refs)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

DEADLINE_MARGIN_S = 12 * 60    # stop this long before the deadline: enough time to save + upload


def train(optimizer_name: str, config: dict):
    """
    Train (resumable) with the specified optimizer; evaluate at every 0.1x of the training data.

    Args:
        optimizer_name: adamw | mars | lion | muon | sophia  (or the category names variance_reduced /
                        memory_efficient / matrix_based).
        config:         Loaded from configs/part2.yaml.
    """
    optimizer_name = ALIASES.get(optimizer_name, optimizer_name)
    tag = config.get("run_tag")                       # hyper-parameter sweep run: own files / results key / WandB run
    run_name = f"{optimizer_name}__{tag}" if tag else optimizer_name
    model_cfg, train_cfg, eval_cfg = config["model"], config["training"], config.get("eval", {})
    out_cfg, rcfg = config.get("output", {}), config.get("resume", {})
    ckpt_dir, assets_dir = out_cfg.get("ckpt_dir", "assets"), out_cfg.get("assets_dir", "assets")
    os.makedirs(assets_dir, exist_ok=True)
    fresh = rcfg.get("fresh", False)

    set_seed(train_cfg["seed"])
    device = get_device()
    amp_ctx, scaler = get_amp(device)

    hub = Hub(f"{config.get('hub', {}).get('repo_prefix', 'anlp-a2-opt')}-resume",
              enabled=rcfg.get("hub_sync", True) and not config.get("debug", False))
    last_path = os.path.join(ckpt_dir, f"ckpt_p2_{run_name}_last.pt")
    final_path = os.path.join(ckpt_dir, f"ckpt_p2_{run_name}_final.pt")
    repo_last, repo_final = f"p2_{run_name}_last.pt", f"p2_{run_name}_final.pt"
    results_path = os.path.join(assets_dir, "part2_results.json")

    # --- Data ---
    dcfg = config["dataset"]
    raw = load_dataset(dcfg["name"], split=dcfg["train_split"])
    tokenizer = get_tokenizer(config, raw, hub, fresh)
    corpus = build_corpus(tokenizer, raw, config)
    n_ctx, bs, accum = model_cfg["n_ctx"], train_cfg["batch_size"], train_cfg["gradient_accumulation_steps"]
    train_ds, val_ds, test_ds = (ChunkDataset(corpus[k], n_ctx) for k in ("train", "val", "test"))
    num_workers = train_cfg.get("num_workers", 0)
    pin = torch.cuda.is_available()
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)

    # 1x the dataset = one pass over the training chunks, in whole optimizer steps
    n_batches = len(train_ds) // bs
    n_steps = n_batches // accum
    tokens_per_step = bs * accum * n_ctx
    total_tokens = n_steps * tokens_per_step
    eval_steps = sorted({max(1, round(n_steps * i / 10)) for i in range(1, 11)})
    print(f"[train] {len(train_ds):,} train chunks -> {n_steps:,} optimizer steps, {total_tokens:,} tokens (=1.0x)")
    batches = epoch_batches(len(train_ds), bs, train_cfg["seed"], 0)      # fixed order, identical for every optimizer

    # --- Model (same as variant 1: dense MLP) ---
    transformer_config = TransformerConfig(
        d_model=model_cfg["d_model"], n_heads=model_cfg["n_heads"], n_layers=model_cfg["n_layers"], n_ctx=n_ctx,
        d_ff=model_cfg["d_ff"], vocab_size=tokenizer.get_vocab_size(), dropout=model_cfg["dropout"],
        moe_variant=1,  # always dense MLP for part 2
    )
    model = Transformer(transformer_config).to(device)
    print(f"[params] Part2-{optimizer_name}: {count_params(model):,}")

    # --- Optimizer (hand-written, see optimizers.py) ---
    optimizer = get_optimizer(optimizer_name, model, config)
    warmup_frac, min_ratio = train_cfg.get("warmup_frac", 0.05), train_cfg.get("min_lr_ratio", 0.1)
    hessian_k = getattr(optimizer, "hessian_update_interval", None) if getattr(optimizer, "needs_hessian", False) else None

    # --- Loop state / resume ---
    S = dict(step=0, history=[], done=False)
    if not fresh:
        if not os.path.exists(last_path):
            hub.pull(repo_last, last_path)
        ck = safe_load(last_path, "cpu")
        if ck is not None and ck.get("optimizer") == optimizer_name and ck.get("n_steps") == n_steps \
                and ck.get("config") == asdict(transformer_config):
            model.load_state_dict(ck["model_state"])
            optimizer.load_state_dict(ck["optimizer_state"])
            if ck.get("scaler_state") and hasattr(scaler, "load_state_dict"):
                scaler.load_state_dict(ck["scaler_state"])
            S.update(ck["state"])
            restore_rng(ck.get("rng", {}))
            print(f"[resume] continuing {optimizer_name} from step {S['step']}/{n_steps}"
                  + ("  [already finished]" if S["done"] else ""))
        elif ck is not None:
            print("[resume] checkpoint does not match the current setup -> starting from scratch")

    def snapshot():
        return {"optimizer": optimizer_name, "n_steps": n_steps, "config": asdict(transformer_config),
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if hasattr(scaler, "state_dict") else None,
                "rng": rng_state(), "state": dict(S)}

    ckptr = Checkpointer(last_path, hub, repo_last, rcfg.get("every_minutes", 10), rcfg.get("hub_every_minutes", 30))

    def write_results():
        try:
            res = load_json(results_path, default={})
            res[run_name] = S["history"]
            save_json(res, results_path)
        except Exception as e:
            print(f"[results] could not write {results_path} ({e})")

    write_results()                                   # a fresh re-run replaces the old curve; a resume restores it
    if S["done"]:
        if not os.path.exists(final_path):
            hub.pull(repo_final, final_path)
        print("[train] nothing to do (optimizer already trained).")
        return

    # --- Logging (stable run id => a resumed session continues the same WandB run) ---
    wandb_cfg = config.get("wandb", {})
    logger = Logger(
        project=wandb_cfg.get("project", "anlp-a2-part2"), entity=wandb_cfg.get("entity"),
        name=f"optimizer-{run_name}", enabled=wandb_cfg.get("enabled", True),
        tags=["part2", optimizer_name] + (["sweep"] if tag else []),
        run_id=None if fresh else f"p2-{run_name}",
        config={"optimizer": optimizer_name, "run_name": run_name, "hyperparameters": config["optimizers"].get(optimizer_name, {}),
                "total_tokens": total_tokens, "n_steps": n_steps, **model_cfg, **train_cfg},
    )

    def run_eval(step):
        """Validation loss + test BLEU. Never raises: a failed eval is logged and training goes on."""
        try:
            val_loss = evaluate(model, val_loader, device, amp_ctx, train_cfg.get("eval_batches"))
            bleu = evaluate_bleu(model, tokenizer, test_ds, device, amp_ctx, eval_cfg.get("prompt_len", 64),
                                 eval_cfg.get("gen_len", 32), eval_cfg.get("bleu_samples", 256))
        except Exception:
            print("[eval] FAILED (training continues):\n" + traceback.format_exc())
            return
        finally:
            model.train()
        frac = step / n_steps
        rec = {"step": step, "tokens_seen": step * tokens_per_step, "dataset_fraction": round(frac, 3),
               "val_loss": val_loss, "val_ppl": compute_perplexity(val_loss), "bleu": bleu}
        print(f"  [{run_name}] {frac:.1f}x | val_loss={val_loss:.4f} | ppl={rec['val_ppl']:.2f} | bleu={bleu:.2f}")
        logger.log({"dataset_fraction": frac, "tokens_seen": rec["tokens_seen"], "val_loss": val_loss,
                    "val_perplexity": rec["val_ppl"], "test_bleu": bleu}, step=step)
        S["history"] = [h for h in S["history"] if h["step"] != step] + [rec]
        write_results()
        if train_cfg.get("save_intermediate_ckpts", False):
            try:
                save_checkpoint(model, step, os.path.join(ckpt_dir, f"ckpt_p2_{run_name}_{frac:.1f}x.pt"))
            except Exception as e:
                print(f"[ckpt] could not save intermediate checkpoint ({e})")

    # --- Training Loop (exactly n_steps optimizer steps = one pass over the data) ---
    model.train()
    run_loss, run_n, bad, group_finite = 0.0, 0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    skip = S["step"] * accum                          # micro-batches already consumed
    loader = DataLoader(train_ds, batch_sampler=batches[skip:], num_workers=num_workers, pin_memory=pin,
                        persistent_workers=num_workers > 0)
    pbar = tqdm(total=n_steps, initial=S["step"], desc=f"[{run_name}]", mininterval=30)
    micro = 0
    for x, y in loader:
        if micro % accum == 0:
            set_lr(optimizer, lr_scale(S["step"] / n_steps, warmup_frac, min_ratio))
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with amp_ctx():
            _, loss = model(x, targets=y)
        if torch.isfinite(loss):
            scaler.scale(loss / accum).backward()
            run_loss += loss.item(); run_n += 1; bad = 0
        else:   # skip a poisoned micro-batch instead of corrupting the weights
            bad += 1
            print(f"[warn] non-finite loss at step {S['step']} (skipped micro-batch, {bad} in a row)")
            if bad >= 50:
                raise RuntimeError("50 consecutive non-finite losses - training has diverged")
        micro += 1
        group_finite += int(bool(torch.isfinite(loss)))
        if micro % accum != 0:
            continue
        if group_finite == 0:   # every micro-batch of this step was poisoned: nothing to step with -> the run has diverged
            optimizer.zero_grad(set_to_none=True)
            group_finite = 0
            if bad >= 4:
                raise RuntimeError("training diverged (non-finite loss in every micro-batch)")
            continue
        group_finite = 0

        scaler.unscale_(optimizer)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get("grad_clip", 1.0))
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        S["step"] += 1
        step = S["step"]
        pbar.update(1)

        # Sophia: every k steps estimate the diagonal Hessian from labels sampled from the model itself
        if hessian_k and step % hessian_k == 0:
            try:
                with amp_ctx():
                    logits, _ = model(x)
                y_hat = torch.distributions.Categorical(logits=logits.float()).sample()
                loss_hat = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y_hat.reshape(-1))
                scaler.scale(loss_hat).backward()
                optimizer.update_hessian(bs=x.numel(), grad_scale=scaler.get_scale())
            except Exception:
                print("[sophia] Hessian estimate failed (skipped):\n" + traceback.format_exc())
            optimizer.zero_grad(set_to_none=True)

        if step % train_cfg["log_every"] == 0 and run_n:
            logger.log({"train_loss": run_loss / run_n, "lr": optimizer.param_groups[0]["lr"],
                        "grad_norm": float(gnorm), "dataset_fraction": step / n_steps}, step=step)
            pbar.set_postfix(loss=f"{run_loss / run_n:.3f}")
            run_loss, run_n = 0.0, 0
        if step in eval_steps:
            run_eval(step)
            ckptr.save(snapshot())                    # always right after an eval
        if ckptr.due():
            ckptr.save(snapshot())
        if seconds_left() < DEADLINE_MARGIN_S:
            print("[deadline] session time almost over -> saving + backing up, then exiting (re-run to resume)")
            ckptr.finish(snapshot())
            raise OutOfTime()
        if step >= n_steps:
            break
    pbar.close()

    if not any(h["step"] == n_steps for h in S["history"]):
        run_eval(n_steps)                             # make sure the 1.0x point exists
    save_checkpoint(model, S["step"], final_path)
    S["done"] = True
    ckptr.finish(snapshot())
    hub.push(final_path, repo_final, squash=False)
    hub.push(results_path, "assets/part2_results.json", squash=False)
    logger.finish()
    print(f"[train] Part 2 ({run_name}) done.")
