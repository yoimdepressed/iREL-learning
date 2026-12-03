"""
scripts/preflight.py — run this BEFORE any long job:  python scripts/preflight.py 1   (or 2)

Checks everything that could silently ruin a 10 h run: GPU, free disk, Hugging Face write access (uploads and
downloads a small test file to the private backup repo), WandB login, and that the datasets are reachable.
Prints PASS / WARN / FAIL for each item; the exit code is 1 only if a FATAL item failed.
"""

import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

part = int(sys.argv[1]) if len(sys.argv) > 1 else 1
cfg = yaml.safe_load(open(f"configs/part{part}.yaml", encoding="utf-8"))
fatal = False


def report(level, name, detail=""):
    global fatal
    print(f"[{level}] {name} {detail}")
    if level == "FAIL":
        fatal = True


# ---- GPU ----
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    report("PASS", "GPU", f"{p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}")
    if p.major < 8:
        report("PASS", "mixed precision", "fp16 + GradScaler will be used (this GPU has no native bf16)")
else:
    report("FAIL", "GPU", "none found -> Notebook settings > Accelerator must be a GPU (T4 / P100)")

# ---- disk ----
free = shutil.disk_usage(".").free / 2**30
report("PASS" if free > 15 else "FAIL", "free disk", f"{free:.0f} GB")

# ---- Hugging Face private backup repo ----
from src.persist import Hub

hub = Hub(f"{cfg.get('hub', {}).get('repo_prefix', 'anlp-a2')}-resume")
if hub.ok:
    token = f"preflight-{random.randint(0, 10**9)}"
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.txt"), os.path.join(d, "b.txt")
        open(a, "w").write(token)
        hub.push(a, "preflight.txt", squash=False)
        got = hub.pull("preflight.txt", b) and open(b).read() == token
    report("PASS" if got else "FAIL", "HF backup repo upload + download", f"({hub.repo_id})")
else:
    report("WARN", "HF backup", "DISABLED - training still works, but a dead session loses everything since the last "
                                "local checkpoint and the public upload at the end will fail. Add the HF_TOKEN secret.")

# ---- WandB ----
try:
    import wandb
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        raise RuntimeError("WANDB_API_KEY is not set")
    wandb.login(key=key, verify=True)
    report("PASS", "WandB login", f"(user: {wandb.Api().viewer.username}; set WANDB_ENTITY if your team differs)")
except Exception as e:
    report("WARN", "WandB", f"{type(e).__name__}: {str(e)[:150]} -> runs will NOT be logged to WandB")

# ---- datasets reachable ----
try:
    from huggingface_hub import HfApi
    name = cfg["dataset"]["name"]
    HfApi().dataset_info(name)
    report("PASS", "dataset reachable", name)
except Exception as e:
    report("FAIL", "dataset", f"{type(e).__name__}: {str(e)[:150]} (is Internet switched ON in the notebook settings?)")

print("\nPRE-FLIGHT " + ("FAILED - fix the FAIL items above before continuing" if fatal else "OK"))
sys.exit(1 if fatal else 0)
