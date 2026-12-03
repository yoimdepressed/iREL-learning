"""
src/part1/train.py — Training loop for Part 1 (MoE variants).

Every variant sees exactly the same token stream (same seed, same batch order, same token budget) so that the five
FFN variants are compared at constant training tokens. Tokens are counted as REAL (non-pad) tokens. The LR schedule
(linear warm-up + cosine decay) is a function of the fraction of the token budget consumed.

Crash safety (see src/persist.py):
  * every `resume.every_minutes` a full resumable checkpoint `ckpt_v{v}_last.pt` (model + optimizer + scaler + data
    position + history) is written atomically; every `resume.hub_every_minutes` it is backed up to a private HF repo
  * re-running the same command resumes from it (locally, or from the HF backup if the disk was wiped)
  * evaluation failures are caught and logged, they never kill the run
  * when RUN_DEADLINE_TS (unix time) is close, the run is saved + backed up and exits with code 3
"""

import os
import traceback
from dataclasses import asdict

import torch
from tqdm import tqdm

from src.part1.dataset import SRC_LANGS, build_datasets, epoch_batches, get_text_iterator, make_loader
from src.part1.evaluate import evaluate_nll, save_checkpoint
from src.part1.model import Transformer, TransformerConfig, count_active_params
from src.part1.tokenizer import build_tokenizer, load_tokenizer
from src.persist import Checkpointer, Hub, OutOfTime, restore_rng, rng_state, safe_load, seconds_left
from src.utils import (Logger, get_amp, get_device, compute_perplexity, count_params, lr_scale,
                       make_param_groups, save_json, set_lr, set_seed)


VARIANT_NAMES = {
    1: "dense-mlp",
    2: "moe-4experts-top1",
    3: "moe-4experts-top2",
    4: "moe-1shared-3routed",
    5: "moe-same-active-params",
}

DEADLINE_MARGIN_S = 12 * 60    # stop this long before the deadline: enough time to save + upload


def train(variant: int, config: dict):
    """
    Full (resumable) training run for a single FFN variant.

    Args:
        variant: 1–5 (selects FFN type via TransformerConfig)
        config:  Loaded from configs/part1.yaml
    """
    train_cfg, model_cfg = config["training"], config["model"]
    out_cfg, rcfg = config.get("output", {}), config.get("resume", {})
    ckpt_dir, assets_dir = out_cfg.get("ckpt_dir", "assets"), out_cfg.get("assets_dir", "assets")
    os.makedirs(assets_dir, exist_ok=True)
    fresh = rcfg.get("fresh", False)

    set_seed(train_cfg["seed"])
    device = get_device()
    amp_ctx, scaler = get_amp(device)

    hub = Hub(f"{config.get('hub', {}).get('repo_prefix', 'anlp-a2')}-resume",
              enabled=rcfg.get("hub_sync", True) and not config.get("debug", False))
    last_path = os.path.join(ckpt_dir, f"ckpt_v{variant}_last.pt")
    best_path = os.path.join(ckpt_dir, f"ckpt_v{variant}_best.pt")
    final_path = os.path.join(ckpt_dir, f"ckpt_v{variant}_final.pt")
    repo_last, repo_best, repo_final = (f"p1_v{variant}_{k}.pt" for k in ("last", "best", "final"))

    # --- Tokenizer (restored from the backup if present, so a restarted session uses the IDENTICAL one) ---
    tokenizer_path = config.get("tokenizer", {}).get("path", "assets/tokenizer.json")
    os.makedirs(os.path.dirname(tokenizer_path) or ".", exist_ok=True)
    if not os.path.exists(tokenizer_path) and not fresh:
        hub.pull("tokenizer_p1.json", tokenizer_path)
    if os.path.exists(tokenizer_path):
        tokenizer = load_tokenizer(tokenizer_path)
    else:
        tokenizer = build_tokenizer(
            texts_iterator=get_text_iterator(config),
            vocab_size=config["tokenizer"]["vocab_size"],
            save_path=tokenizer_path,
        )
        hub.push(tokenizer_path, "tokenizer_p1.json", squash=False)

    # --- Model ---
    transformer_config = TransformerConfig(
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        n_ctx=model_cfg["n_ctx"],
        d_ff=model_cfg["d_ff"],
        vocab_size=tokenizer.get_vocab_size(),
        dropout=model_cfg["dropout"],
        moe_variant=variant,
        aux_loss_coef=config.get("moe", {}).get("aux_loss_coef", 0.01),
    )
    assert config["dataset"]["max_length"] - 1 <= model_cfg["n_ctx"], "dataset.max_length must be <= model.n_ctx + 1"
    model = Transformer(transformer_config).to(device)
    n_total, n_active = count_params(model), count_active_params(model)
    print(f"[params] Variant {variant} ({VARIANT_NAMES[variant]}): {n_total:,} total | {n_active:,} active per token")

    # --- Optimizer (torch.optim is allowed in Part 1) ---
    optimizer = torch.optim.AdamW(
        make_param_groups(model, train_cfg["weight_decay"]),
        lr=train_cfg["learning_rate"], betas=tuple(train_cfg.get("betas", [0.9, 0.95])),
    )
    target_tokens = train_cfg["num_tokens_target"]
    warmup_frac = train_cfg.get("warmup_frac", 0.05)
    grad_accum = train_cfg["gradient_accumulation_steps"]
    eval_every = train_cfg["eval_every_tokens"]

    # --- Loop state (overwritten when resuming) ---
    S = dict(epoch=0, batch_in_epoch=0, step=0, micro=0, tokens_seen=0, next_eval=eval_every,
             best_val_loss=float("inf"), history=[], last_train=float("nan"), done=False)

    if not fresh:
        if not os.path.exists(last_path):
            hub.pull(repo_last, last_path)
        ck = safe_load(last_path, "cpu")
        if ck is not None and ck.get("config") == asdict(transformer_config) and ck.get("variant") == variant:
            model.load_state_dict(ck["model_state"])
            optimizer.load_state_dict(ck["optimizer_state"])
            if ck.get("scaler_state") and hasattr(scaler, "load_state_dict"):
                scaler.load_state_dict(ck["scaler_state"])
            S.update(ck["state"])
            restore_rng(ck.get("rng", {}))
            print(f"[resume] continuing variant {variant} from step {S['step']} "
                  f"({S['tokens_seen']:,} / {target_tokens:,} tokens)" + ("  [already finished]" if S["done"] else ""))
        elif ck is not None:
            print("[resume] checkpoint does not match the current config -> starting from scratch")
        if S["step"] > 0 and not S["done"] and not os.path.exists(best_path):
            S["best_val_loss"] = float("inf")   # best weights were lost with the disk -> re-select from here on

    def snapshot():
        return {"variant": variant, "config": asdict(transformer_config), "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if hasattr(scaler, "state_dict") else None,
                "rng": rng_state(), "state": dict(S)}

    ckptr = Checkpointer(last_path, hub, repo_last, rcfg.get("every_minutes", 10), rcfg.get("hub_every_minutes", 30))

    if S["done"]:   # a previous session finished this variant: just make sure best/final exist locally
        for local, remote in ((best_path, repo_best), (final_path, repo_final)):
            if not os.path.exists(local):
                hub.pull(remote, local)
        print("[train] nothing to do (variant already trained).")
        return

    # --- Data ---
    data = build_datasets(tokenizer, config, names=("train", "validation"))
    loss_on_source = train_cfg.get("loss_on_source", False)
    num_workers = train_cfg.get("num_workers", 0)
    val_loader = make_loader(data["validation"], tokenizer, train_cfg["batch_size"], shuffle=False)

    # --- Logging (stable run id => a resumed session continues the same WandB run) ---
    wandb_cfg = config.get("wandb", {})
    logger = Logger(
        project=wandb_cfg.get("project", "anlp-a2-part1"), entity=wandb_cfg.get("entity"),
        name=f"variant-{variant}-{VARIANT_NAMES[variant]}", enabled=wandb_cfg.get("enabled", True),
        tags=["part1", f"variant-{variant}"], run_id=None if fresh else f"p1-variant-{variant}",
        config={"variant": variant, "variant_name": VARIANT_NAMES[variant], "params_total": n_total,
                "params_active": n_active, **model_cfg, **train_cfg, "moe": config.get("moe", {})},
    )
    logger.summary({"params_total": n_total, "params_active": n_active})

    def run_eval(step, tokens_seen, train_loss):
        """Validation loss/perplexity on the English target; also logs the expert load. Never raises."""
        try:
            model.set_usage_tracking(True)
            model.reset_expert_usage()
            res = evaluate_nll(model, val_loader, device, amp_ctx, max_batches=train_cfg.get("eval_batches"))
            usage = model.get_expert_usage()
        except Exception:
            print("[eval] FAILED (training continues):\n" + traceback.format_exc())
            return None
        finally:
            model.set_usage_tracking(False)
            model.reset_expert_usage()
            model.train()

        val_loss = res["tgt_loss"]
        rec = {"step": step, "tokens_seen": tokens_seen, "train_loss": train_loss, "val_loss": val_loss,
               "val_ppl": compute_perplexity(val_loss), "val_loss_full_seq": res["all_loss"]}
        log = {"tokens_seen": tokens_seen, "train_loss": train_loss, "val_loss": val_loss,
               "val_perplexity": rec["val_ppl"], "val_loss_full_seq": res["all_loss"]}
        for lang in SRC_LANGS:
            log[f"val_loss_{lang}"] = res[f"tgt_loss_{lang}"]
        for layer, counts in usage.items():
            frac = (counts.float() / counts.sum().clamp(min=1)).cpu().tolist()
            for e, f in enumerate(frac):
                log[f"expert_usage/layer{layer}_E{e}"] = f
            log[f"expert_max_share/layer{layer}"] = max(frac)
        logger.log(log, step=step)
        S["history"].append(rec)
        try:
            save_json(S["history"], os.path.join(assets_dir, f"part1_history_v{variant}.json"))
        except Exception as e:
            print(f"[eval] could not write history ({e})")
        print(f"[step {step}] tokens={tokens_seen:,} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_ppl={rec['val_ppl']:.2f}")
        return val_loss

    def maybe_save_best(val_loss):
        if val_loss is not None and val_loss < S["best_val_loss"]:
            S["best_val_loss"] = val_loss
            try:
                save_checkpoint(model, S["step"], best_path, tokens_seen=S["tokens_seen"], val_loss=val_loss)
            except Exception as e:
                print(f"[ckpt] could not save best checkpoint ({e}) - continuing")

    # --- Training Loop ---
    model.train()
    run_loss, run_n, bad, group_finite = 0.0, 0, 0, 0
    pbar = tqdm(total=target_tokens, initial=min(S["tokens_seen"], target_tokens), unit="tok", desc=f"v{variant}", mininterval=30)
    optimizer.zero_grad(set_to_none=True)
    aux = None

    finished = S["tokens_seen"] >= target_tokens
    while not finished:
        batches = epoch_batches(len(data["train"]), train_cfg["batch_size"], train_cfg["seed"], S["epoch"])
        loader = make_loader(data["train"], tokenizer, train_cfg["batch_size"], num_workers=num_workers,
                             loss_on_source=loss_on_source, batches=batches[S["batch_in_epoch"]:])
        for batch in loader:
            x, labels = batch["input_ids"].to(device, non_blocking=True), batch["labels"].to(device, non_blocking=True)
            mask = batch["token_mask"].to(device, non_blocking=True)

            if S["micro"] % grad_accum == 0:   # set the LR once per optimizer step
                set_lr(optimizer, lr_scale(S["tokens_seen"] / target_tokens, warmup_frac,
                                           train_cfg.get("min_lr_ratio", 0.1)))

            with amp_ctx():
                _, ce = model(x, targets=labels, token_mask=mask)
                aux = model.aux_loss()
                loss = ce if aux is None else ce + transformer_config.aux_loss_coef * aux
            if torch.isfinite(loss):
                scaler.scale(loss / grad_accum).backward()
                run_loss += ce.item(); run_n += 1; bad = 0
            else:   # skip a poisoned micro-batch instead of corrupting the weights
                bad += 1
                print(f"[warn] non-finite loss at step {S['step']} (skipped micro-batch, {bad} in a row)")
                if bad >= 50:
                    raise RuntimeError("50 consecutive non-finite losses - training has diverged")

            n_tok = int(batch["token_mask"].sum())
            S["tokens_seen"] += n_tok
            S["micro"] += 1
            S["batch_in_epoch"] += 1
            pbar.update(n_tok)

            group_finite += int(bool(torch.isfinite(loss)))
            if S["micro"] % grad_accum != 0:
                continue
            if group_finite == 0:   # every micro-batch of this step was poisoned: the run has diverged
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

            if step % train_cfg["log_every"] == 0 and run_n:
                entry = {"tokens_seen": S["tokens_seen"], "train_loss_running": run_loss / run_n,
                         "lr": optimizer.param_groups[0]["lr"], "grad_norm": float(gnorm)}
                if aux is not None:
                    entry["aux_loss"] = aux.item()
                logger.log(entry, step=step)
                pbar.set_postfix(loss=f"{run_loss / run_n:.3f}")
                S["last_train"] = run_loss / run_n
                run_loss, run_n = 0.0, 0

            if S["tokens_seen"] >= S["next_eval"]:
                maybe_save_best(run_eval(step, S["tokens_seen"], S["last_train"]))
                S["next_eval"] += eval_every
                ckptr.save(snapshot())                       # always right after an eval

            if ckptr.due():
                ckptr.save(snapshot())
            if seconds_left() < DEADLINE_MARGIN_S:
                print("[deadline] session time almost over -> saving + backing up, then exiting (re-run to resume)")
                ckptr.finish(snapshot())
                raise OutOfTime()

            if S["tokens_seen"] >= target_tokens:
                print(f"[train] Reached token target ({S['tokens_seen']:,}), stopping.")
                finished = True
                break
        else:
            S["epoch"] += 1
            S["batch_in_epoch"] = 0
    pbar.close()

    # --- Final evaluation + checkpoints (final = last step, best = lowest validation loss) ---
    maybe_save_best(run_eval(S["step"], S["tokens_seen"], S["last_train"]))
    if not os.path.exists(best_path):
        save_checkpoint(model, S["step"], best_path, tokens_seen=S["tokens_seen"])
    save_checkpoint(model, S["step"], final_path, tokens_seen=S["tokens_seen"], val_loss=S["best_val_loss"])
    S["done"] = True
    ckptr.finish(snapshot())
    hub.push(best_path, repo_best, squash=False)
    hub.push(final_path, repo_final, squash=False)
    logger.summary({"best_val_loss": S["best_val_loss"], "tokens_seen": S["tokens_seen"]})
    logger.finish()
    print(f"[train] Done. Best val loss (English target): {S['best_val_loss']:.4f}")
