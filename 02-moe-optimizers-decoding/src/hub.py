"""
src/hub.py — Hugging Face Hub upload helpers for Parts 1, 2, and 3.

Usage (via main.py):
    uv run python main.py --part 1 --variant 1 --mode push
    uv run python main.py --part 2 --optimizer adamw --mode push
    uv run python main.py --part 3 --mode push

Run `uv run hf auth login` once first. Repos are created public.
"""

import os
import glob

from src.utils import push_files_to_hub


def _repo_prefix(config: dict, part: int) -> str:
    """Return the HF repo id prefix from config, e.g. '2024101006-anlp-a2'."""
    hub_cfg = config.get("hub", {})
    return hub_cfg.get("repo_prefix", f"anlp-a2-p{part}")


def _dirs(config: dict):
    out = config.get("output", {})
    return out.get("ckpt_dir", "assets"), out.get("assets_dir", "assets")


def _collect(directory: str, patterns) -> list:
    paths = []
    for pattern in patterns:
        paths += glob.glob(os.path.join(directory, pattern))
    return paths


def push_part1(variant: int, config: dict):
    """Upload checkpoint + tokenizer + analysis files for Part 1 variant to an HF model repo."""
    prefix = _repo_prefix(config, 1)
    variant_names = {
        1: "dense-mlp",
        2: "moe-4experts-top1",
        3: "moe-4experts-top2",
        4: "moe-1shared-3routed",
        5: "moe-same-active-params",
    }
    name = variant_names.get(variant, f"variant{variant}")
    repo_id = f"{prefix}-p1-{name}"
    ckpt_dir, assets_dir = _dirs(config)

    paths = _collect(ckpt_dir, [f"ckpt_v{variant}_best.pt", f"ckpt_v{variant}_final.pt"])
    paths += _collect(assets_dir, [f"expert_heatmap*_v{variant}.png", f"part1_history_v{variant}.json",
                                   f"part1_samples_v{variant}.txt", "part1_results.json"])
    paths.append(config.get("tokenizer", {}).get("path", "assets/tokenizer.json"))   # needed to use the model
    paths.append("configs/part1.yaml")
    paths = [p for p in paths if os.path.exists(p)]

    print(f"[hub] Pushing variant {variant} to {repo_id}...")
    push_files_to_hub(repo_id=repo_id, paths=paths,
                      commit_message=f"Part 1 variant {variant} ({name})",
                      private=False, repo_type="model")


def push_part2(optimizer_name: str, config: dict):
    """Upload Part 2 optimizer checkpoint + tokenizer + results to HF."""
    from src.part2.optimizers import ALIASES
    optimizer_name = ALIASES.get(optimizer_name, optimizer_name)
    prefix = _repo_prefix(config, 2)
    repo_id = f"{prefix}-p2-{optimizer_name}"
    ckpt_dir, assets_dir = _dirs(config)

    paths = _collect(ckpt_dir, [f"ckpt_p2_{optimizer_name}_*.pt"])
    paths += _collect(assets_dir, ["part2_results.json", "part2_val_loss.png", "part2_bleu.png", "part2_summary.md"])
    paths.append(config.get("tokenizer", {}).get("path", "assets/tokenizer_p2.json"))
    paths.append("configs/part2.yaml")
    paths = [p for p in paths if os.path.exists(p)]

    print(f"[hub] Pushing optimizer '{optimizer_name}' to {repo_id}...")
    push_files_to_hub(repo_id=repo_id, paths=paths,
                      commit_message=f"Part 2 optimizer: {optimizer_name}",
                      private=False, repo_type="model")


def push_part3(config: dict):
    """Upload Part 3 raw generations and results as a HF dataset repo."""
    out_cfg = config.get("output", {})
    hub_cfg = config.get("hub", {})
    prefix = hub_cfg.get("repo_prefix", "anlp-a2")
    repo_id = f"{prefix}-p3-generations"
    assets_dir = out_cfg.get("assets_dir", "assets")

    paths = []
    gen_dir = out_cfg.get("generations_dir", "outputs/part3_generations")
    if os.path.isdir(gen_dir):
        paths.append(gen_dir)
    samples_dir = out_cfg.get("samples_dir", os.path.join(assets_dir, "part3_samples"))
    if os.path.isdir(samples_dir):
        paths.append(samples_dir)
    paths += _collect(assets_dir, ["part3_results.json", "part3_summary.md", "part3_beam_time.png",
                                   "part3_quality.png"])
    paths.append("configs/part3.yaml")
    paths = [p for p in paths if os.path.exists(p)]

    print(f"[hub] Pushing Part 3 generations to {repo_id}...")
    push_files_to_hub(repo_id=repo_id, paths=paths,
                      commit_message="Part 3 decoding strategy generations",
                      private=False, repo_type="dataset")
