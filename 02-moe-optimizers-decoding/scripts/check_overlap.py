"""
scripts/check_overlap.py — how much of the TEST split also occurs in TRAIN? (CPU only, ~1 min)

    python scripts/check_overlap.py

Reports exact-match overlap (lower-cased, whitespace-normalised) of English / Vietnamese / Japanese sentences between the
train split and the test split, for the whole test split and for the first 500 test rows (what the BLEU evaluation uses),
plus sentence-length statistics. A high overlap means the test BLEU is inflated by memorisation of duplicated web text.
"""

import re

from datasets import load_dataset

NAME = "belumind/en-vi-ja-curated-500k-triplets"
ds = load_dataset(NAME)


def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


train = {col: set(norm(x) for x in ds["train"][col]) for col in ("en", "vi", "ja")}
test = ds["test"]
print(f"train rows {len(ds['train']):,} | test rows {len(test):,}")
print(f"unique English sentences in train: {len(train['en']):,} ({len(train['en']) / len(ds['train']):.1%} of rows)")

for label, rows in (("whole test split", test), ("first 500 test rows (BLEU subset)", test.select(range(500)))):
    n = len(rows)
    print(f"\n== {label}: {n} rows")
    for col in ("en", "vi", "ja"):
        hits = sum(norm(x) in train[col] for x in rows[col])
        print(f"   {col} sentence also present verbatim in train: {hits / n:6.1%}")
    both = sum(norm(e) in train["en"] and (norm(v) in train["vi"] or norm(j) in train["ja"])
               for e, v, j in zip(rows["en"], rows["vi"], rows["ja"]))
    print(f"   English AND (vi or ja) verbatim in train:       {both / n:6.1%}")
    words = [len(norm(x).split()) for x in rows["en"]]
    print(f"   English length: mean {sum(words) / n:.1f} words, median {sorted(words)[n // 2]}, "
          f"<=5 words: {sum(w <= 5 for w in words) / n:.0%}")
