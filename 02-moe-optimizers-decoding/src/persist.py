"""
src/persist.py — crash-safety helpers for the long training runs (Kaggle sessions die, notebooks get restarted).

* atomic_save           : write to a temp file, then rename -> a half-written checkpoint can never replace a good one
* Hub                   : backup / restore of files in a PRIVATE Hugging Face repo "<user>/<prefix>-resume".
                          NEVER raises: if there is no token / no internet it just disables itself with a warning,
                          so training is never killed by a backup problem.
* deadline helpers      : the notebook sets RUN_DEADLINE_TS (unix time); training saves + exits cleanly before it.
* ResumeState helpers   : pack / unpack everything that is needed to continue a run exactly where it stopped.
"""

import os
import shutil
import sys
import threading
import time

import torch


# ---------------------------------------------------------------------------
# Atomic save
# ---------------------------------------------------------------------------

def atomic_save(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def safe_load(path: str, map_location="cpu"):
    """torch.load that returns None (instead of raising) for a missing / corrupted file."""
    if not os.path.exists(path):
        return None
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except Exception as e:  # truncated file, version mismatch, ...
        print(f"[resume] could not read {path} ({type(e).__name__}: {e}) -> ignoring it")
        return None


# ---------------------------------------------------------------------------
# Deadline (Kaggle sessions are limited to 12 h)
# ---------------------------------------------------------------------------

def seconds_left() -> float:
    ts = os.environ.get("RUN_DEADLINE_TS")
    return float(ts) - time.time() if ts else float("inf")


class OutOfTime(SystemExit):
    """Raised (as SystemExit code 3) when the deadline is reached; the run was saved and can be resumed."""

    def __init__(self):
        super().__init__(3)


# ---------------------------------------------------------------------------
# Hugging Face backup (private repo)
# ---------------------------------------------------------------------------

class Hub:
    def __init__(self, repo_name: str, enabled: bool = True):
        self.api, self.repo_id, self._thread = None, None, None
        if not enabled:
            return
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if not token:
            print("[hub] no HF_TOKEN in the environment -> cloud backup / resume DISABLED (local files only)")
            return
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
            user = api.whoami()["name"]
            self.repo_id = f"{user}/{repo_name}"
            api.create_repo(self.repo_id, repo_type="model", private=True, exist_ok=True)
            self.api = api
            print(f"[hub] cloud backup enabled -> https://huggingface.co/{self.repo_id} (private)")
        except Exception as e:
            print(f"[hub] cloud backup DISABLED ({type(e).__name__}: {e})")

    @property
    def ok(self) -> bool:
        return self.api is not None

    def pull(self, name_in_repo: str, local_path: str) -> bool:
        """Download one file if it exists in the repo. Returns True on success."""
        if not self.ok:
            return False
        try:
            from huggingface_hub import hf_hub_download
            tmp = hf_hub_download(self.repo_id, name_in_repo, repo_type="model", token=self.api.token,
                                  force_download=True)
            os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
            shutil.copyfile(tmp, local_path)
            print(f"[hub] restored {name_in_repo} -> {local_path}")
            return True
        except Exception as e:
            if "404" not in str(e) and "not found" not in str(e).lower():
                print(f"[hub] could not restore {name_in_repo} ({type(e).__name__}: {str(e)[:120]})")
            return False

    def _push(self, local_path: str, name_in_repo: str, squash: bool):
        try:
            self.api.upload_file(path_or_fileobj=local_path, path_in_repo=name_in_repo, repo_id=self.repo_id,
                                 repo_type="model", commit_message=f"backup {name_in_repo}")
            if squash:   # drop the old LFS versions, otherwise a 400 MB checkpoint x 40 uploads fills the quota
                try:
                    self.api.super_squash_history(repo_id=self.repo_id, repo_type="model")
                except Exception:
                    pass
            print(f"[hub] backed up {name_in_repo}")
        except Exception as e:
            print(f"[hub] backup of {name_in_repo} failed ({type(e).__name__}: {str(e)[:120]}) - continuing")

    def push(self, local_path: str, name_in_repo: str, background: bool = False, squash: bool = True):
        if not self.ok or not os.path.exists(local_path):
            return
        if not background:
            self.wait()
            return self._push(local_path, name_in_repo, squash)
        if self._thread is not None and self._thread.is_alive():
            return                                        # previous upload still running: skip this one
        self._thread = threading.Thread(target=self._push, args=(local_path, name_in_repo, squash), daemon=True)
        self._thread.start()

    def wait(self):
        if self._thread is not None and self._thread.is_alive():
            self._thread.join()


# ---------------------------------------------------------------------------
# Small helper used by both training loops
# ---------------------------------------------------------------------------

class Checkpointer:
    """
    Writes the resumable 'last' checkpoint locally every `every_minutes` and backs it up to the Hub every
    `hub_every_minutes`. `maybe_save(state_fn)` is called once per optimizer step (cheap: just a clock check).
    """

    def __init__(self, path: str, hub: Hub, name_in_repo: str, every_minutes: float = 10, hub_every_minutes: float = 30):
        self.path, self.hub, self.name = path, hub, name_in_repo
        self.every, self.hub_every = every_minutes * 60, hub_every_minutes * 60
        self.t_local = self.t_hub = time.time()

    def save(self, state: dict, push: bool = False):
        try:
            atomic_save(state, self.path)
            self.t_local = time.time()
            if push or time.time() - self.t_hub >= self.hub_every:
                self.hub.push(self.path, self.name, background=not push)
                self.t_hub = time.time()
        except Exception as e:
            print(f"[resume] WARNING: could not write {self.path} ({type(e).__name__}: {e}) - training continues")

    def due(self) -> bool:
        return time.time() - self.t_local >= self.every

    def finish(self, state: dict = None):
        """Final flush: local save (optional) + synchronous upload."""
        if state is not None:
            self.save(state, push=True)
        else:
            self.hub.push(self.path, self.name, background=False)
        self.hub.wait()


def rng_state() -> dict:
    s = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def restore_rng(s: dict):
    try:
        torch.set_rng_state(s["torch"])
        if "cuda" in s and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(s["cuda"])
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Small result files (json / png / md / txt): restore before eval+plot, back up after every stage
# ---------------------------------------------------------------------------

_SMALL = (".json", ".png", ".md", ".txt")


def backup_dir(hub: Hub, local_dir: str):
    if not hub.ok or not os.path.isdir(local_dir):
        return
    for f in sorted(os.listdir(local_dir)):
        if f.endswith(_SMALL):
            hub.push(os.path.join(local_dir, f), f"assets/{f}", squash=False)


def restore_dir(hub: Hub, local_dir: str):
    """Download every assets/* file of the backup repo that is not already present locally."""
    if not hub.ok:
        return
    try:
        names = [n for n in hub.api.list_repo_files(hub.repo_id) if n.startswith("assets/")]
    except Exception as e:
        print(f"[hub] could not list backup files ({e})")
        return
    for n in names:
        local = os.path.join(local_dir, os.path.basename(n))
        if not os.path.exists(local):
            hub.pull(n, local)
