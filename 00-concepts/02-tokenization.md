# Tokenization

## What even is a token?

Whitespace splitting sounds fine until you hit hyphens, numbers, dates,
abbreviations, emojis, code-mixing ("kal meeting hai na?"), or speech
disfluencies ("uh, um"). Then there are scripts with **no word boundaries**:
Chinese and Japanese (logographic), and Thai, Lao, Khmer (abugidas). Also,
words aren't a finite set, so you get **out-of-vocabulary (OOV)** words.

Morphemes don't make it easier. In Chinese, each character is basically a
morpheme. In agglutinative languages like **Telugu**, one "word" can pack a
whole phrase's worth of meaning.

We tokenize mainly for **efficiency**: a smaller vocabulary means simpler,
faster computation.

Levels: character → sub-word → word → sentence. At the character level,
UTF-8 uses 1–4 bytes per character.

## Sub-word methods

| Method | How it builds the vocab | Good | Bad |
|---|---|---|---|
| **WordPiece** (BERT) | start from characters, merge the pair that most increases **likelihood**; greedy longest-match at encode time | popular, solid | unseen characters become `<UNK>`, weak on agglutinative / no-space languages and domain text |
| **Unigram LM** (→ SentencePiece) | start *big*, repeatedly drop the sub-words whose removal hurts likelihood least (EM) | principled, can sample segmentations | expensive to train, seed vocab and prune % are knobs, not deterministic |
| **SentencePiece** | treats space as a normal character, works on raw text, uses ULM | language-independent | same as ULM |
| **BPE** | start from characters, repeatedly merge the **most frequent** pair (`t`+`h` → `th`) | simple, fast, deterministic, handles OOV | greedy so it can be globally suboptimal, depends on the corpus, doesn't match linguistic units |
| **Byte-level BPE** (GPT-2 onward, Llama 3, Qwen) | same, but over UTF-8 bytes | no OOV ever, any script, robust to noise | non-Latin scripts get **much longer** sequences, so they cost more |

That last point bugged me. Hindi or Japanese text costs more tokens (so more
compute and money) than the same sentence in English. **Parity-aware BPE**
tries to fix this by picking the merge that helps the *worst-compressed
language* (a max–min objective) instead of the global average.

## No tokenization at all

The argument: tokenizers aren't how humans read, they're bad with numbers and
characters ("how many r's in strawberry"), and they're fragile to noise and
domain shifts. Options: models on raw bytes (MegaByte, MambaByte, SpaceByte),
continuous encoders, or hybrids that learn their own chunking.

**Byte Latent Transformer (BLT):**
- A small **local encoder** turns bytes into **patches**. The real BLT cuts
  patches where the *next-byte entropy* is high, so hard parts get smaller
  patches.
- A big **latent transformer** runs over patches, which is where the compute
  goes, but on a much shorter sequence.
- A small **local decoder** turns patches back into bytes (it uses byte n-gram
  embeddings and cross-attention).

## What I took away from building it

I wrote BPE from scratch and a BLT (fixed patch size 4) in
[01](../01-transformers-from-scratch/), and the tokenizer turned out to matter
more than any architecture change. BPE on a `{0,1}` bitstream broke byte
alignment and the models never recovered. The byte-level BLT hit 98.5%. I also
learned the hard way that patching can **leak the future** if you're not
careful about which patch each byte is allowed to see.

For the Vietnamese/Japanese translation model in
[02·A](../02-moe-optimizers-decoding/#a-mixture-of-experts) I used
**byte-level BPE** precisely because the input isn't romanized. Japanese
stayed the harder language throughout.
