"""
src/part1/dataset.py — Dataloader for Part 1 (Vi/Ja -> En translation).

Dataset: belumind/en-vi-ja-curated-500k-triplets  (train / validation / test splits already provided)
Each triplet (en, vi, ja) produces two samples:
    - "VI: {vi_text} EN: {en_text}"
    - "JA: {ja_text} EN: {en_text}"

A sample is   [BOS] <prefix tokens: "VI: src EN:">  <target tokens: " en">  [EOS]
The prefix and the target are tokenised separately and concatenated, so training and generation see exactly the
same token boundary (generation prompt = [BOS] + prefix).

The model is a decoder-only LM. By default the loss is computed on the English target only
(training.loss_on_source=false); perplexity is always reported on the English target tokens.

Splitting is done at the TRIPLET level (the provided train/validation/test splits), so the Vi->En and Ja->En
samples of one sentence never end up on different sides of a split.
"""

from array import array

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer

from src.part1.tokenizer import get_pad_id, get_bos_id, get_eos_id


LANG_TAG = {"vi": "VI:", "ja": "JA:"}
SRC_LANGS = ("vi", "ja")


def format_prefix(lang: str, src: str) -> str:
    return f"{LANG_TAG[lang]} {src.strip()} EN:"


def format_target(en: str) -> str:
    return " " + en.strip()


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------

def _cap(ds, n):
    return ds.select(range(min(n, len(ds)))) if n else ds


def load_splits(config: dict) -> dict:
    """Return {"train": HF Dataset, "validation": ..., "test": ...} with the optional triplet caps applied."""
    dcfg = config["dataset"]
    raw = load_dataset(dcfg["name"])
    splits = {}
    for name, cap_key in (("train", "train_triplets"), ("validation", "val_triplets"), ("test", "test_triplets")):
        if name not in raw:
            raise KeyError(f"split '{name}' missing in {dcfg['name']} (found {list(raw.keys())})")
        splits[name] = _cap(raw[name], dcfg.get(cap_key))
    return splits


def get_text_iterator(config: dict):
    """
    Yield formatted training strings for BPE training ("VI: ... EN: ...", "JA: ... EN: ...") so that the tags
    and the three scripts all end up well represented in the vocabulary.
    """
    n = config.get("tokenizer", {}).get("train_triplets")
    raw = _cap(load_dataset(config["dataset"]["name"], split="train"), n)
    for row in raw:
        en, vi, ja = row["en"], row["vi"], row["ja"]
        if not (en and vi and ja):
            continue
        yield format_prefix("vi", vi) + format_target(en)
        yield format_prefix("ja", ja) + format_target(en)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TranslationDataset(Dataset):
    """
    Pre-tokenised samples stored in one flat int32 array (small memory footprint even for ~900k samples).

    __getitem__ -> (ids LongTensor (L,), prefix_len int, lang_idx int)
        prefix_len = number of tokens of [BOS] + prefix; the target (incl. EOS) is ids[prefix_len:].
    Samples longer than n_ctx tokens are dropped.
    """

    def __init__(self, rows, tokenizer: Tokenizer, n_ctx: int, langs=SRC_LANGS, keep_text: bool = False,
                 chunk: int = 20000):
        self.n_ctx = n_ctx
        self.langs = tuple(langs)
        self.pad_id, bos, eos = get_pad_id(tokenizer), get_bos_id(tokenizer), get_eos_id(tokenizer)

        flat, offsets = array("i"), array("q", [0])
        prefix_len, lang_idx = array("i"), array("b")
        self.en_text, self.src_text = [], []
        dropped = 0

        en_all = [str(x or "").strip() for x in rows["en"]]
        for li, lang in enumerate(self.langs):
            src_all = [str(x or "").strip() for x in rows[lang]]
            for s in range(0, len(en_all), chunk):
                en, src = en_all[s:s + chunk], src_all[s:s + chunk]
                keep = [i for i in range(len(en)) if en[i] and src[i]]
                pre = tokenizer.encode_batch([format_prefix(lang, src[i]) for i in keep], add_special_tokens=False)
                tgt = tokenizer.encode_batch([format_target(en[i]) for i in keep], add_special_tokens=False)
                for i, p, t in zip(keep, pre, tgt):
                    if 2 + len(p.ids) + len(t.ids) > n_ctx:
                        dropped += 1
                        continue
                    flat.append(bos); flat.extend(p.ids); flat.extend(t.ids); flat.append(eos)
                    offsets.append(len(flat))
                    prefix_len.append(1 + len(p.ids))
                    lang_idx.append(li)
                    if keep_text:
                        self.en_text.append(en[i]); self.src_text.append(src[i])

        self.flat = np.frombuffer(flat, dtype=np.int32)
        self.offsets = np.frombuffer(offsets, dtype=np.int64)
        self.prefix_len = np.frombuffer(prefix_len, dtype=np.int32)
        self.lang_idx = np.frombuffer(lang_idx, dtype=np.int8)
        print(f"[dataset] {len(self):,} samples ({'+'.join(self.langs)}), dropped {dropped:,} longer than {n_ctx} "
              f"tokens, {self.flat.size:,} tokens")

    def __len__(self):
        return len(self.prefix_len)

    def __getitem__(self, idx):
        ids = torch.from_numpy(self.flat[self.offsets[idx]:self.offsets[idx + 1]].astype(np.int64))
        return ids, int(self.prefix_len[idx]), int(self.lang_idx[idx])

    def prompt_ids(self, idx) -> list:
        """[BOS] + prefix tokens of sample idx (what the model gets at test time)."""
        return self.flat[self.offsets[idx]:self.offsets[idx] + self.prefix_len[idx]].tolist()


def collate_fn(batch, pad_id: int, loss_on_source: bool = False):
    """
    Dynamic padding to the longest sequence of the batch (right padding).

    Returns dict:
        input_ids  (B, L-1)   tokens fed to the model
        labels     (B, L-1)   training labels (-100 = ignored)
        labels_tgt (B, L-1)   labels restricted to the English target (+EOS)  -> perplexity
        labels_all (B, L-1)   labels for every real token
        token_mask (B, L-1)   True for real (non-pad) input tokens
        lang       (B,)       index into SRC_LANGS
    """
    B = len(batch)
    L = max(len(ids) for ids, _, _ in batch)
    seq = torch.full((B, L), pad_id, dtype=torch.long)
    plen = torch.empty(B, dtype=torch.long)
    lang = torch.empty(B, dtype=torch.long)
    for b, (ids, p, li) in enumerate(batch):
        seq[b, :len(ids)] = ids
        plen[b], lang[b] = p, li

    inputs, nxt = seq[:, :-1], seq[:, 1:]
    valid = torch.arange(L - 1).unsqueeze(0) < (torch.tensor([len(ids) for ids, _, _ in batch]) - 1).unsqueeze(1)
    is_tgt = valid & (torch.arange(L - 1).unsqueeze(0) >= (plen - 1).unsqueeze(1))
    labels_all = torch.where(valid, nxt, torch.full_like(nxt, -100))
    labels_tgt = torch.where(is_tgt, nxt, torch.full_like(nxt, -100))
    return {
        "input_ids": inputs,
        "labels": labels_all if loss_on_source else labels_tgt,
        "labels_tgt": labels_tgt,
        "labels_all": labels_all,
        "token_mask": inputs != pad_id,
        "lang": lang,
    }


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_datasets(tokenizer: Tokenizer, config: dict, names=("train", "validation", "test")) -> dict:
    """{split_name: TranslationDataset} (val / test keep the raw text for BLEU)."""
    n_ctx = config["dataset"]["max_length"]
    splits = load_splits(config)
    return {n: TranslationDataset(splits[n], tokenizer, n_ctx, keep_text=(n != "train")) for n in names}


def epoch_batches(n: int, batch_size: int, seed: int, epoch: int, drop_last: bool = True) -> list:
    """
    Explicit list of index-batches for one epoch. Because it is a pure function of (seed, epoch) a resumed run can
    rebuild the same order and simply skip the batches it already consumed. Same seed => same order for every variant.
    """
    g = torch.Generator()
    g.manual_seed(seed * 1000 + epoch)
    perm = torch.randperm(n, generator=g).tolist()
    nb = n // batch_size if drop_last else -(-n // batch_size)
    return [perm[i * batch_size:(i + 1) * batch_size] for i in range(nb)]


def make_loader(ds, tokenizer, batch_size, shuffle=False, seed=0, num_workers=0, loss_on_source=False,
                drop_last=False, batches=None):
    """DataLoader. Pass `batches` (list of index lists, see epoch_batches) for a reproducible / resumable order."""
    from functools import partial
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=num_workers > 0,
              collate_fn=partial(collate_fn, pad_id=get_pad_id(tokenizer), loss_on_source=loss_on_source))
    if batches is not None:
        return DataLoader(ds, batch_sampler=batches, **kw)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, drop_last=drop_last, **kw)
