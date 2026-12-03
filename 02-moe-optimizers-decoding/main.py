# Force non-interactive matplotlib backend BEFORE any other import.
# This fixes the Kaggle/Jupyter conflict where system matplotlibrc sets
# backend = module://matplotlib_inline.backend_inline which is not
# available inside our uv venv.
import os as _os
_os.environ.setdefault("MPLBACKEND", "Agg")

"""
main.py — Entry point for the three experiments: MoE, optimizers, decoding

Usage (--mode defaults: part 1 -> train, part 2 -> train, part 3 -> eval):

    # Part 1
    uv run python main.py --part 1 --variant 1                    # train (variants 1..5)
    uv run python main.py --part 1 --variant 1 --mode eval        # test PPL + BLEU + heatmaps
    uv run python main.py --part 1 --mode plot                    # compare all 5 variants
    uv run python main.py --part 1 --variant 1 --mode push        # checkpoint -> Hugging Face

    # Part 2
    uv run python main.py --part 2 --optimizer adamw              # adamw | mars | lion | muon | sophia
    uv run python main.py --part 2 --mode plot
    uv run python main.py --part 2 --optimizer adamw --mode push

    # Part 3
    uv run python main.py --part 3 --strategy greedy
    uv run python main.py --part 3 --strategy topk --k 50
    uv run python main.py --part 3 --strategy topp --p 0.9
    uv run python main.py --part 3 --strategy beam --beam_width 4
    uv run python main.py --part 3 --strategy all                 # every configuration of configs/part3.yaml
    uv run python main.py --part 3 --mode plot
    uv run python main.py --part 3 --mode push                    # raw generations -> HF dataset repo

Add --debug to ANY command to run a tiny, CPU-friendly version (small model/data, no wandb)
in order to check that the whole pipeline works before spending GPU hours.
"""

import argparse
import copy
import os

import yaml

# category names (README) are aliases of the concrete optimizers: variance_reduced=mars, memory_efficient=lion, matrix_based=muon
OPT_CHOICES = ["adamw", "mars", "lion", "muon", "sophia",
               "variance_reduced", "memory_efficient", "matrix_based"]


def load_config(part: int, path: str = None) -> dict:
    config_path = path or f"configs/part{part}.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_debug(config: dict, part: int) -> dict:
    """Shrink everything so a full train+eval cycle takes a few minutes on a CPU."""
    c = copy.deepcopy(config)
    c["debug"] = True
    c.setdefault("wandb", {})["enabled"] = False
    if part in (1, 2):
        c["model"].update(d_model=128, n_heads=4, n_layers=2, d_ff=512, n_ctx=128)
        c["tokenizer"].update(vocab_size=3000)
        c["tokenizer"]["path"] = f"artifacts/debug/tokenizer_p{part}.json"
        c["output"].update(ckpt_dir=f"artifacts/debug/part{part}", assets_dir="artifacts/debug/assets",
                           outputs_dir="artifacts/debug/outputs")
        c["training"].update(num_workers=0)
    if part == 1:
        c["tokenizer"]["train_triplets"] = 3000
        c["dataset"].update(max_length=128, train_triplets=3000, val_triplets=200, test_triplets=200,
                            cache_dir="artifacts/debug/cache")
        c["training"].update(batch_size=16, gradient_accumulation_steps=1, num_tokens_target=250_000,
                             eval_every_tokens=100_000, eval_batches=5, log_every=5, warmup_frac=0.1)
        c["eval"].update(bleu_per_lang=20, usage_batches=5, batch_size=16, max_new_tokens=40)
    if part == 2:
        c["tokenizer"]["train_docs"] = 2000
        c["dataset"].update(max_train_tokens=200_000, max_val_chunks=64, max_test_chunks=64)
        c["training"].update(batch_size=8, gradient_accumulation_steps=1, eval_batches=5, log_every=5)
        c["eval"].update(prompt_len=48, gen_len=16, bleu_samples=16)
    if part == 3:
        c["dataset"].update(max_samples=8, min_samples=8)
        c["generation"].update(max_new_tokens=16)
        c["strategies"] = {"greedy": {}, "topk": {"k": [10], "temperature": [1.0]},
                           "topp": {"p": [0.9], "temperature": [1.0]}, "beam": {"widths": [1, 2]}}
        c["output"].update(generations_dir="artifacts/debug/part3_generations",
                           samples_dir="artifacts/debug/part3_samples",
                           results_file="artifacts/debug/part3_results.json", assets_dir="artifacts/debug")
    return c


def cloud(config: dict):
    """Private HF backup repo used for resume + result files (disabled in --debug or without HF_TOKEN)."""
    from src.persist import Hub
    rc = config.get("resume", {})
    return Hub(f"{config.get('hub', {}).get('repo_prefix', 'anlp-a2')}-resume",
               enabled=rc.get("hub_sync", True) and not config.get("debug", False))


def main():
    parser = argparse.ArgumentParser(description="MoE, optimizers and decoding experiments")
    parser.add_argument("--part", type=int, required=True, choices=[1, 2, 3], help="Which part to run")
    parser.add_argument("--mode", type=str, default=None, choices=["train", "eval", "plot", "push"],
                        help="part 1/2: train|eval|plot|push (default train); part 3: eval|plot|push (default eval)")
    parser.add_argument("--config", type=str, default=None, help="path to an alternative YAML config")
    parser.add_argument("--debug", action="store_true", help="tiny CPU-friendly run for smoke-testing")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. optimizers.lion.lr=3e-4 (repeatable)")
    parser.add_argument("--tag", type=str, default=None,
                        help="Part 2: name suffix for a hyper-parameter sweep run (own checkpoint / results key / WandB run)")
    parser.add_argument("--fresh", action="store_true", help="ignore any resume checkpoint and start training from scratch")

    # Part 1
    parser.add_argument("--variant", type=int, choices=[1, 2, 3, 4, 5],
                        help="Part 1: FFN variant (1=MLP, 2=MoE-top1, 3=MoE-top2, 4=shared+routed, 5=same-active)")
    parser.add_argument("--ckpt", type=str, default="best", help="Part 1 eval: 'best', 'final' or a .pt path")
    # Part 2
    parser.add_argument("--optimizer", type=str, choices=OPT_CHOICES, help="Part 2: which optimizer")
    # Part 3
    parser.add_argument("--strategy", type=str, choices=["greedy", "topk", "topp", "beam", "all"],
                        help="Part 3: decoding strategy")
    parser.add_argument("--k", type=int, default=None, help="Top-k value")
    parser.add_argument("--p", type=float, default=None, help="Top-p value")
    parser.add_argument("--beam_width", type=int, default=None, help="Beam width")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")

    args = parser.parse_args()
    config = load_config(args.part, args.config)
    if args.debug:
        config = apply_debug(config, args.part)
        print("[debug] tiny configuration active")
    for ov in args.override:
        key, val = ov.split("=", 1)
        node = config
        for k in key.split(".")[:-1]:
            node = node.setdefault(k, {})
        try:                                  # YAML reads "3e-4" as a string, so try numbers first
            parsed = int(val)
        except ValueError:
            try:
                parsed = float(val)
            except ValueError:
                parsed = yaml.safe_load(val)
        node[key.split(".")[-1]] = parsed
    if args.tag:
        config["run_tag"] = args.tag
    if args.fresh:
        config.setdefault("resume", {})["fresh"] = True
    mode = args.mode or ("eval" if args.part == 3 else "train")

    if args.part == 1:
        from src.persist import backup_dir, restore_dir
        assets = config.get("output", {}).get("assets_dir", "assets")
        ckpt_dir = config.get("output", {}).get("ckpt_dir", "assets")
        if mode == "plot":
            from src.part1.analysis import compare_variants
            hub = cloud(config)
            restore_dir(hub, assets)
            compare_variants(config)
            return backup_dir(hub, assets)
        assert args.variant is not None, "Must specify --variant for part 1"
        if mode == "train":
            from src.part1.train import train
            train(variant=args.variant, config=config)
            backup_dir(cloud(config), assets)
        elif mode == "eval":
            from src.part1.evaluate import evaluate_variant
            hub = cloud(config)
            restore_dir(hub, assets)
            tok = config.get("tokenizer", {}).get("path", "assets/tokenizer.json")
            if not os.path.exists(tok):
                hub.pull("tokenizer_p1.json", tok)
            if args.ckpt in ("best", "final"):   # the training session may have been a different machine
                path = os.path.join(ckpt_dir, f"ckpt_v{args.variant}_{args.ckpt}.pt")
                if not os.path.exists(path):
                    hub.pull(f"p1_v{args.variant}_{args.ckpt}.pt", path)
            evaluate_variant(args.variant, config, ckpt=args.ckpt)
            backup_dir(hub, assets)
        elif mode == "push":
            from src.hub import push_part1
            hub = cloud(config)
            for k in ("best", "final"):          # restore from the private backup if this is a fresh machine
                path = os.path.join(ckpt_dir, f"ckpt_v{args.variant}_{k}.pt")
                if not os.path.exists(path):
                    hub.pull(f"p1_v{args.variant}_{k}.pt", path)
            tok = config.get("tokenizer", {}).get("path", "assets/tokenizer.json")
            if not os.path.exists(tok):
                hub.pull("tokenizer_p1.json", tok)
            restore_dir(hub, assets)
            push_part1(args.variant, config)

    elif args.part == 2:
        from src.persist import backup_dir, restore_dir
        assets = config.get("output", {}).get("assets_dir", "assets")
        ckpt_dir = config.get("output", {}).get("ckpt_dir", "assets")
        if mode == "plot":
            from src.part2.plot import plot_part2
            hub = cloud(config)
            restore_dir(hub, assets)
            plot_part2(config)
            return backup_dir(hub, assets)
        assert args.optimizer is not None, "Must specify --optimizer for part 2"
        if mode == "train":
            from src.part2.train import train
            train(optimizer_name=args.optimizer, config=config)
            backup_dir(cloud(config), assets)
        elif mode == "push":
            from src.hub import push_part2
            from src.part2.optimizers import ALIASES
            name = ALIASES.get(args.optimizer, args.optimizer)
            hub = cloud(config)
            path = os.path.join(ckpt_dir, f"ckpt_p2_{name}_final.pt")
            if not os.path.exists(path):
                hub.pull(f"p2_{name}_final.pt", path)
            tok = config.get("tokenizer", {}).get("path", "assets/tokenizer_p2.json")
            if not os.path.exists(tok):
                hub.pull("tokenizer_p2.json", tok)
            restore_dir(hub, assets)
            push_part2(args.optimizer, config)
        else:
            raise SystemExit("part 2 has modes: train | plot | push (evaluation happens during training)")

    else:
        if mode == "plot":
            from src.part3.plot import plot_part3
            return plot_part3(config)
        if mode == "push":
            from src.hub import push_part3
            return push_part3(config)
        assert args.strategy is not None, "Must specify --strategy for part 3"
        from src.part3.evaluate import evaluate
        evaluate(strategy=args.strategy, config=config, k=args.k, p=args.p,
                 beam_width=args.beam_width, temperature=args.temperature)


if __name__ == "__main__":
    main()