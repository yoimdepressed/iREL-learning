"""
train.py — Module 7: Training Loop with WandB Logging
=======================================================
Usage (on ADA GPU server):
    python src/train.py --config C1 --data_dir Dataset_A1
    python src/train.py --config C2 --data_dir Dataset_A1
    ... (C3, C4, C5)

For C5 (BLT), the BLTTransformer is used instead of Seq2SeqTransformer.
Everything else (optimiser, scheduler, logging) is identical across configs.

WandB: set your API key before running:
    export WANDB_API_KEY=your_key_here
"""

import os
import sys
import time
import argparse
import math

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
import wandb

# Make src/ importable when running as `python src/train.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset            import get_dataloaders
from src.models.transformer import build_model, CONFIG_MAP
from src.models.blt         import BLTTransformer


# ---------------------------------------------------------------------------
# Hyperparameters  (IDENTICAL for C1-C5 as required by assignment)
# ---------------------------------------------------------------------------

HPARAMS = dict(
    d_model        = 256,
    num_enc_layers = 4,
    num_dec_layers = 4,
    num_heads      = 8,
    d_ff           = 1024,
    num_kv_heads   = 2,       # for GQA (C3)
    # max_len=256: after BPE with vocab=8000, binary strings compress well within 256.
    # Keeping 256 (not 512) ensures safe GPU memory on Kaggle T4 with batch_size=32.
    max_len        = 256,
    dropout        = 0.1,
    vocab_size     = 8000,    # BPE vocab size — larger vocab = richer tokens = faster convergence
    # batch_size=32 fits on Kaggle T4 (16GB) and gives stable gradients.
    batch_size     = 32,
    lr             = 3e-4,
    weight_decay   = 1e-2,
    warmup_steps   = 2000,    # longer warmup = more stable early training
    max_epochs     = 50,
    patience       = 5,       # early stopping
    clip_grad_norm = 1.0,
    label_smoothing = 0.1,
    # BLT-specific (C5)
    d_local        = 128,
    patch_size     = 4,
    local_heads    = 4,
    d_ff_local     = 256,
)


# ---------------------------------------------------------------------------
# Learning rate schedule: linear warmup → cosine decay
# ---------------------------------------------------------------------------

def get_lr(step: int, d_model: int, warmup_steps: int) -> float:
    """
    Transformer learning rate schedule (Vaswani et al. 2017).
        lr = d_model^(-0.5) × min(step^(-0.5), step × warmup^(-1.5))
    Scaled by base_lr so it peaks at ~3e-4 after warmup.
    """
    if step == 0:
        step = 1
    return (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)


def build_scheduler(optimiser, warmup_steps, total_steps):
    """Cosine decay after linear warmup."""
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)


# ---------------------------------------------------------------------------
# Build model for config C1-C5
# ---------------------------------------------------------------------------

def build_model_for_config(config: str, meta: dict, hp: dict) -> nn.Module:
    """Returns the right model class depending on config."""
    common = dict(
        d_model        = hp['d_model'],
        num_enc_layers = hp['num_enc_layers'],
        num_dec_layers = hp['num_dec_layers'],
        num_heads      = hp['num_heads'],
        d_ff           = hp['d_ff'],
        num_kv_heads   = hp['num_kv_heads'],
        max_len        = hp['max_len'],
        dropout        = hp['dropout'],
        enc_pad_id     = meta['enc_pad_id'],
        dec_pad_id     = meta['dec_pad_id'],
    )
    if config == 'C5':
        model = BLTTransformer(
            byte_vocab        = meta['enc_vocab_size'],
            d_model           = hp['d_model'],
            d_local           = hp['d_local'],
            num_global_layers = hp['num_enc_layers'],
            num_heads         = hp['num_heads'],
            local_heads       = hp['local_heads'],
            d_ff              = hp['d_ff'],
            d_ff_local        = hp['d_ff_local'],
            patch_size        = hp['patch_size'],
            max_len           = hp['max_len'],
            dropout           = hp['dropout'],
            pad_id            = meta['enc_pad_id'],
        )
    else:
        model = build_model(
            config         = config,
            enc_vocab_size = meta['enc_vocab_size'],
            dec_vocab_size = meta['dec_vocab_size'],
            **common,
        )
    return model


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

def train_one_epoch(
    model, loader, optimiser, scheduler, scaler,
    device, epoch, config, hp, global_step
):
    model.train()
    criterion = nn.CrossEntropyLoss(
        ignore_index=-100,
        label_smoothing=hp['label_smoothing'],
    )

    total_loss, total_tokens, correct_tokens = 0.0, 0, 0

    for batch_idx, batch in enumerate(loader):
        enc_in  = batch['encoder_input'].to(device)
        dec_in  = batch['decoder_input'].to(device)
        labels  = batch['labels'].to(device)
        enc_mask = batch['encoder_mask'].to(device)
        dec_mask = batch['decoder_mask'].to(device)

        optimiser.zero_grad()

        with autocast(enabled=(device.type == 'cuda')):
            logits = model(enc_in, dec_in, enc_mask, dec_mask)
            # logits: (B, T, V);  labels: (B, T)
            B, T, V = logits.shape
            loss = criterion(logits.view(B * T, V), labels.view(B * T))

        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        nn.utils.clip_grad_norm_(model.parameters(), hp['clip_grad_norm'])
        scaler.step(optimiser)
        scaler.update()
        scheduler.step()
        global_step += 1

        # Token-level accuracy (exclude padding)
        with torch.no_grad():
            preds = logits.argmax(dim=-1)      # (B, T)
            valid = (labels != -100)
            n_valid   = valid.sum().item()
            n_correct = ((preds == labels) & valid).sum().item()

        total_loss   += loss.item() * n_valid
        total_tokens += n_valid
        correct_tokens += n_correct

        current_lr = scheduler.get_last_lr()[0]

        # Log every 10 steps
        if global_step % 10 == 0:
            wandb.log({
                f'{config}/train_loss':     loss.item(),
                f'{config}/train_tok_acc':  n_correct / max(n_valid, 1),
                f'{config}/learning_rate':  current_lr,
                f'{config}/epoch':          epoch,
                'global_step':              global_step,
            })

        if batch_idx % 50 == 0:
            print(f"  [Epoch {epoch} | Step {global_step}] "
                  f"loss={loss.item():.4f}  "
                  f"tok_acc={n_correct/max(n_valid,1)*100:.1f}%  "
                  f"lr={current_lr:.2e}", flush=True)

    avg_loss = total_loss / max(total_tokens, 1)
    avg_acc  = correct_tokens / max(total_tokens, 1)
    return avg_loss, avg_acc, global_step


# ---------------------------------------------------------------------------
# Validation step
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device, config, hp):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss, total_tokens, correct_tokens = 0.0, 0, 0

    for batch in loader:
        enc_in   = batch['encoder_input'].to(device)
        dec_in   = batch['decoder_input'].to(device)
        labels   = batch['labels'].to(device)
        enc_mask = batch['encoder_mask'].to(device)
        dec_mask = batch['decoder_mask'].to(device)

        with autocast(enabled=(device.type == 'cuda')):
            logits = model(enc_in, dec_in, enc_mask, dec_mask)
            B, T, V = logits.shape
            loss = criterion(logits.view(B * T, V), labels.view(B * T))

        preds   = logits.argmax(dim=-1)
        valid   = (labels != -100)
        n_valid = valid.sum().item()

        total_loss     += loss.item() * n_valid
        total_tokens   += n_valid
        correct_tokens += ((preds == labels) & valid).sum().item()

    avg_loss = total_loss / max(total_tokens, 1)
    avg_acc  = correct_tokens / max(total_tokens, 1)
    return avg_loss, avg_acc


# ---------------------------------------------------------------------------
# GPU memory logger (for report comparison)
# ---------------------------------------------------------------------------

def log_gpu_memory(config, step):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved  = torch.cuda.memory_reserved()  / 1e9
        wandb.log({
            f'{config}/gpu_mem_allocated_GB': allocated,
            f'{config}/gpu_mem_reserved_GB':  reserved,
            'global_step': step,
        })
        return allocated
    return 0.0


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"Config: {args.config}  |  Device: {device}")
    print(f"{'='*60}\n")

    hp = HPARAMS.copy()
    if args.epochs:
        hp['max_epochs'] = args.epochs

    # ── Directories ──────────────────────────────────────────────────────
    run_dir       = os.path.join('outputs', args.config)
    tok_dir       = os.path.join('outputs', 'tokenizers')
    checkpoint_dir = os.path.join(run_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────
    print("Loading data...")
    train_loader, val_loader, test_loader, meta = get_dataloaders(
        data_dir       = args.data_dir,
        config         = args.config,
        vocab_size     = hp['vocab_size'],
        max_len        = hp['max_len'],
        batch_size     = hp['batch_size'],
        num_workers    = args.num_workers,
        tokenizer_dir  = tok_dir,
    )
    print(f"  enc_vocab={meta['enc_vocab_size']}, dec_vocab={meta['dec_vocab_size']}")
    print(f"  train={len(train_loader.dataset)}, "
          f"val={len(val_loader.dataset)}, "
          f"test={len(test_loader.dataset)}\n")

    # ── Model ─────────────────────────────────────────────────────────────
    print("Building model...")
    model = build_model_for_config(args.config, meta, hp).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {params:,}\n")

    # ── Optimiser + Scheduler ─────────────────────────────────────────────
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay']
    )
    total_steps = len(train_loader) * hp['max_epochs']
    scheduler   = build_scheduler(optimiser, hp['warmup_steps'], total_steps)
    scaler      = GradScaler(enabled=(device.type == 'cuda'))

    # ── WandB ─────────────────────────────────────────────────────────────
    wandb.init(
        project = 'anlp-assignment1',
        name    = f'config-{args.config}',
        config  = {**hp, 'config': args.config,
                   'enc_vocab': meta['enc_vocab_size'],
                   'dec_vocab': meta['dec_vocab_size'],
                   'params': params},
    )
    wandb.watch(model, log='gradients', log_freq=100)

    # ── Resume from checkpoint if exists ──────────────────────────────────
    best_ckpt  = os.path.join(checkpoint_dir, 'best.pt')
    last_ckpt  = os.path.join(checkpoint_dir, 'last.pt')
    start_epoch, global_step, best_val_loss = 1, 0, float('inf')
    patience_counter = 0

    if args.resume and os.path.exists(last_ckpt):
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimiser.load_state_dict(ckpt['optimiser'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch      = ckpt['epoch'] + 1
        global_step      = ckpt['global_step']
        best_val_loss    = ckpt['best_val_loss']
        patience_counter = ckpt.get('patience_counter', 0)
        print(f"Resumed from epoch {ckpt['epoch']}, step {global_step}\n")

    # ── Training loop ─────────────────────────────────────────────────────
    print("Starting training...\n")
    t0 = time.time()

    for epoch in range(start_epoch, hp['max_epochs'] + 1):
        epoch_t0 = time.time()

        train_loss, train_acc, global_step = train_one_epoch(
            model, train_loader, optimiser, scheduler, scaler,
            device, epoch, args.config, hp, global_step
        )
        val_loss, val_acc = evaluate(model, val_loader, device, args.config, hp)
        mem_gb = log_gpu_memory(args.config, global_step)

        epoch_time = time.time() - epoch_t0
        print(f"\nEpoch {epoch}/{hp['max_epochs']}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc*100:.2f}%  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc*100:.2f}%  "
              f"time={epoch_time:.0f}s  gpu={mem_gb:.2f}GB\n", flush=True)

        wandb.log({
            f'{args.config}/epoch_train_loss': train_loss,
            f'{args.config}/epoch_train_acc':  train_acc,
            f'{args.config}/epoch_val_loss':   val_loss,
            f'{args.config}/epoch_val_acc':    val_acc,
            f'{args.config}/epoch_time_sec':   epoch_time,
            'epoch': epoch,
        })

        # Save last checkpoint (always)
        torch.save({
            'epoch':           epoch,
            'global_step':     global_step,
            'model':           model.state_dict(),
            'optimiser':       optimiser.state_dict(),
            'scheduler':       scheduler.state_dict(),
            'best_val_loss':   best_val_loss,
            'patience_counter': patience_counter,
            'config':          args.config,
            'hparams':         hp,
        }, last_ckpt)

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_ckpt)
            print(f"  ✅ New best val_loss={val_loss:.4f} → saved to {best_ckpt}")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{hp['patience']})")
            if patience_counter >= hp['patience']:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

    total_time = time.time() - t0
    print(f"\nTraining complete in {total_time/60:.1f} min.")

    # ── Final test evaluation ─────────────────────────────────────────────
    print("\nLoading best model for test evaluation...")
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, device, args.config, hp)
    print(f"Test  loss={test_loss:.4f}  acc={test_acc*100:.2f}%")

    wandb.log({
        f'{args.config}/test_loss':       test_loss,
        f'{args.config}/test_token_acc':  test_acc,
        f'{args.config}/total_train_min': total_time / 60,
    })

    wandb.finish()
    print(f"\nCheckpoints saved in: {checkpoint_dir}")
    print("Done! Upload best.pt to HuggingFace Hub.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Train ANLP Assignment 1 Transformer')
    p.add_argument('--config',      type=str, required=True,
                   choices=['C1','C2','C3','C4','C5'],
                   help='Which configuration to train')
    p.add_argument('--data_dir',    type=str, default='Dataset_A1',
                   help='Path to dataset directory')
    p.add_argument('--epochs',      type=int, default=None,
                   help='Override max epochs (default: 20)')
    p.add_argument('--num_workers', type=int, default=4,
                   help='DataLoader workers')
    p.add_argument('--resume',      action='store_true',
                   help='Resume from last checkpoint if it exists')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
