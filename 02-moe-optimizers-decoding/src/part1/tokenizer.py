"""
src/part1/tokenizer.py — Train a BPE tokenizer on the Vi/Ja/En dataset.

The tokenizer must handle non-romanized Vietnamese and Japanese characters,
so we train from scratch on the actual dataset text rather than using a
pre-existing English-only tokenizer.
"""

import os
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing


# Special tokens
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


def build_tokenizer(
    texts_iterator,        # iterable of strings (all train text)
    vocab_size: int = 32000,
    save_path: str = "assets/tokenizer.json",
) -> Tokenizer:
    """
    Train a BPE tokenizer from scratch on the provided texts.

    Args:
        texts_iterator: Iterator over raw strings (Vi + Ja + En text mixed).
        vocab_size:     Target vocabulary size.
        save_path:      Where to save the trained tokenizer JSON.

    Returns:
        Trained Tokenizer object.
    """
    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    # Without a ByteLevel *decoder* decode() returns raw byte-level symbols ("Ġthe", mojibake for
    # Vietnamese / Japanese), which would silently ruin BLEU.
    tokenizer.decoder = decoders.ByteLevel()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        initial_alphabet=ByteLevel.alphabet(),   # all 256 bytes -> any Vi/Ja string is encodable, no <unk>
        show_progress=True,
    )

    print("[tokenizer] Training BPE tokenizer...")
    tokenizer.train_from_iterator(texts_iterator, trainer=trainer)

    # Add BOS/EOS post-processing
    bos_id = tokenizer.token_to_id(BOS_TOKEN)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    tokenizer.post_processor = TemplateProcessing(
        single=f"{BOS_TOKEN}:0 $A:0 {EOS_TOKEN}:0",
        pair=f"{BOS_TOKEN}:0 $A:0 {EOS_TOKEN}:0 $B:0 {EOS_TOKEN}:0",
        special_tokens=[(BOS_TOKEN, bos_id), (EOS_TOKEN, eos_id)],
    )

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    tokenizer.save(save_path)
    print(f"[tokenizer] Saved to {save_path} | vocab size: {tokenizer.get_vocab_size()}")
    return tokenizer


def load_tokenizer(path: str = "assets/tokenizer.json") -> Tokenizer:
    """Load a previously saved tokenizer."""
    tokenizer = Tokenizer.from_file(path)
    print(f"[tokenizer] Loaded from {path} | vocab size: {tokenizer.get_vocab_size()}")
    return tokenizer


def get_pad_id(tokenizer: Tokenizer) -> int:
    return tokenizer.token_to_id(PAD_TOKEN)


def get_bos_id(tokenizer: Tokenizer) -> int:
    return tokenizer.token_to_id(BOS_TOKEN)


def get_eos_id(tokenizer: Tokenizer) -> int:
    return tokenizer.token_to_id(EOS_TOKEN)
