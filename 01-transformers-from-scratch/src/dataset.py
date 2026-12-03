"""
dataset.py — Module 1: Custom BPE Tokenizer + Dataset/DataLoader classes
==========================================================================
- BPETokenizer: trained from scratch (no HuggingFace), works for both
  natural-language plaintext and binary cipher strings.
- TokenizedDataset: for C1–C4, applies BPE to encoder (cipher) and decoder (plain).
- ByteDataset:      for C5  (BLT), feeds raw bytes — no tokenizer at all.
- get_dataloaders(): single entry-point used by train.py.
"""

import os
import re
import json
import random
from collections import defaultdict
from typing import List, Tuple, Dict, Optional

import torch
from torch.utils.data import Dataset, DataLoader


# ===========================================================================
# BPE Tokenizer  (built from scratch — no HuggingFace / SentencePiece)
# ===========================================================================

class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer implemented from first principles.

    Algorithm
    ---------
    1. Start with a character-level vocabulary.
    2. Count the frequency of every adjacent token pair in the corpus.
    3. Merge the most-frequent pair into a new token.
    4. Repeat until vocab_size is reached.

    Supports both:
      - word-level BPE (natural language, splits on spaces, uses </w> marker)
      - sequence-level BPE (binary strings, no word boundaries)
    """

    PAD = '<pad>'
    BOS = '<bos>'
    EOS = '<eos>'
    UNK = '<unk>'
    SPECIAL = [PAD, BOS, EOS, UNK]

    def __init__(self, vocab_size: int = 2000, word_level: bool = True):
        """
        Parameters
        ----------
        vocab_size : target vocabulary size (including special tokens).
        word_level : if True, split on spaces and use </w> end-of-word marker
                     (good for plaintext). If False, treat each sample as one
                     continuous sequence (good for binary cipher strings).
        """
        self.vocab_size = vocab_size
        self.word_level = word_level

        self.merges: List[Tuple[str, str]] = []
        self.merge_dict: Dict[Tuple[str, str], str] = {}
        self.vocab: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _corpus_to_sequences(self, corpus: List[str]) -> Dict[Tuple[str, ...], int]:
        """Convert raw corpus to a frequency dict of token-tuple sequences."""
        freq: Dict[Tuple[str, ...], int] = defaultdict(int)
        if self.word_level:
            for text in corpus:
                for word in text.split(' '):
                    if word:
                        freq[tuple(word) + ('</w>',)] += 1
        else:
            # Sequence-level: each sample is one long sequence
            # To keep memory sane, chunk long binary strings into fixed windows
            WINDOW = 64
            for text in corpus:
                for start in range(0, len(text) - 1, WINDOW):
                    chunk = text[start: start + WINDOW]
                    if chunk:
                        freq[tuple(chunk)] += 1
        return freq

    def _get_pair_freqs(
        self, seqs: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, str], int]:
        pair_freq: Dict[Tuple[str, str], int] = defaultdict(int)
        for seq, cnt in seqs.items():
            for i in range(len(seq) - 1):
                pair_freq[(seq[i], seq[i + 1])] += cnt
        return pair_freq

    def _apply_merge(
        self,
        pair: Tuple[str, str],
        seqs: Dict[Tuple[str, ...], int],
    ) -> Dict[Tuple[str, ...], int]:
        """Replace every occurrence of `pair` in all sequences."""
        a, b = pair
        merged = a + b
        new_seqs: Dict[Tuple[str, ...], int] = {}
        for seq, cnt in seqs.items():
            new_seq: List[str] = []
            i = 0
            while i < len(seq):
                if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                    new_seq.append(merged)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            new_seqs[tuple(new_seq)] = cnt
        return new_seqs

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, corpus: List[str], verbose: bool = True) -> None:
        """Learn BPE merge rules from a list of strings."""

        # --- Build base character vocabulary ---
        base_chars: set = set()
        for text in corpus:
            base_chars.update(text)
        if self.word_level:
            base_chars.add('</w>')

        self.vocab = {}
        for tok in self.SPECIAL:
            self.vocab[tok] = len(self.vocab)
        for ch in sorted(base_chars):
            self.vocab[ch] = len(self.vocab)

        num_merges = max(0, self.vocab_size - len(self.vocab))

        # --- Initialise sequences ---
        seqs = self._corpus_to_sequences(corpus)

        self.merges = []
        self.merge_dict = {}

        for step in range(num_merges):
            pair_freqs = self._get_pair_freqs(seqs)
            if not pair_freqs:
                break

            best = max(pair_freqs, key=pair_freqs.get)
            if pair_freqs[best] < 2:
                break  # no pair appears more than once → done

            new_token = best[0] + best[1]
            self.merges.append(best)
            self.merge_dict[best] = new_token
            self.vocab[new_token] = len(self.vocab)
            seqs = self._apply_merge(best, seqs)

            if verbose and (step + 1) % 200 == 0:
                print(f"  [{step+1}/{num_merges}] merged {best!r} → '{new_token}' "
                      f"(freq={pair_freqs[best]})")

        self.id_to_token = {v: k for k, v in self.vocab.items()}
        print(f"BPE training done. Vocab size: {len(self.vocab)}")

    # ------------------------------------------------------------------
    # Encoding / Decoding
    # ------------------------------------------------------------------

    def _tokenize_word(self, word: str) -> List[str]:
        """Apply learned merges greedily to a single word."""
        if self.word_level:
            tokens: List[str] = list(word) + ['</w>']
        else:
            tokens = list(word)

        # Apply merges iteratively
        changed = True
        while changed:
            changed = False
            i = 0
            out: List[str] = []
            while i < len(tokens):
                if i < len(tokens) - 1:
                    pair = (tokens[i], tokens[i + 1])
                    if pair in self.merge_dict:
                        out.append(self.merge_dict[pair])
                        i += 2
                        changed = True
                        continue
                out.append(tokens[i])
                i += 1
            tokens = out
        return tokens

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        """Encode a string into a list of token IDs."""
        ids: List[int] = []
        if add_special:
            ids.append(self.vocab[self.BOS])

        if self.word_level:
            for word in text.split(' '):
                if not word:
                    continue
                for tok in self._tokenize_word(word):
                    ids.append(self.vocab.get(tok, self.vocab[self.UNK]))
        else:
            # Sequence-level: no space splitting
            for tok in self._tokenize_word(text):
                ids.append(self.vocab.get(tok, self.vocab[self.UNK]))

        if add_special:
            ids.append(self.vocab[self.EOS])
        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode a list of token IDs back to a string."""
        tokens: List[str] = []
        for id_ in ids:
            tok = self.id_to_token.get(id_, '')
            if tok in self.SPECIAL or tok == '':
                continue
            tokens.append(tok)
        text = ''.join(tokens)
        if self.word_level:
            # </w> marks end-of-word; replacing it gives one space per word boundary.
            # The space character token (if present) between words adds another → collapse.
            text = text.replace('</w>', ' ')
            text = ' '.join(text.split())  # collapse multiple spaces, strip edges
        return text

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        data = {
            'vocab_size': self.vocab_size,
            'word_level': self.word_level,
            'vocab': self.vocab,
            'merges': [list(m) for m in self.merges],
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Tokenizer saved → {path}")

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        with open(path) as f:
            data = json.load(f)
        tok = cls(data['vocab_size'], data.get('word_level', True))
        tok.vocab = data['vocab']
        tok.id_to_token = {v: k for k, v in tok.vocab.items()}
        tok.merges = [tuple(m) for m in data['merges']]
        tok.merge_dict = {tuple(m): m[0] + m[1] for m in tok.merges}
        print(f"Tokenizer loaded from {path}. Vocab size: {len(tok.vocab)}")
        return tok

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def pad_id(self) -> int:
        return self.vocab[self.PAD]

    @property
    def bos_id(self) -> int:
        return self.vocab[self.BOS]

    @property
    def eos_id(self) -> int:
        return self.vocab[self.EOS]

    @property
    def unk_id(self) -> int:
        return self.vocab[self.UNK]

    def __len__(self) -> int:
        return len(self.vocab)


# ===========================================================================
# Raw data loading + splitting
# ===========================================================================

def load_raw_data(data_dir: str) -> Tuple[List[str], List[str]]:
    """Read brown_cipher.txt and brown_plain.txt, return (ciphers, plains)."""
    cipher_path = os.path.join(data_dir, 'brown_cipher.txt')
    plain_path  = os.path.join(data_dir, 'brown_plain.txt')
    with open(cipher_path, 'r', encoding='utf-8') as f:
        ciphers = [ln.strip() for ln in f if ln.strip()]
    with open(plain_path, 'r', encoding='utf-8') as f:
        plains  = [ln.strip() for ln in f if ln.strip()]
    assert len(ciphers) == len(plains), \
        f"Line count mismatch: cipher={len(ciphers)}, plain={len(plains)}"
    return ciphers, plains


def split_data(
    ciphers: List[str],
    plains:  List[str],
    train_frac: float = 0.8,
    val_frac:   float = 0.1,
    seed: int = 42,
) -> Tuple[Tuple, Tuple, Tuple]:
    """Shuffle and split into train / val / test."""
    rng = random.Random(seed)
    indices = list(range(len(ciphers)))
    rng.shuffle(indices)
    n = len(indices)
    t = int(n * train_frac)
    v = int(n * (train_frac + val_frac))

    def _pick(idx_list):
        return [ciphers[i] for i in idx_list], [plains[i] for i in idx_list]

    return _pick(indices[:t]), _pick(indices[t:v]), _pick(indices[v:])


# ===========================================================================
# Collation helpers
# ===========================================================================

def _make_causal_mask(dec_input: torch.Tensor, pad_id: int) -> torch.Tensor:
    """
    Returns a boolean mask of shape (B, 1, T, T).
    True = position is allowed to attend; False = masked out.
    Combines causal (lower-triangular) mask with padding mask.
    """
    B, T = dec_input.shape
    pad_mask    = (dec_input != pad_id).unsqueeze(1).unsqueeze(2)        # (B,1,1,T)
    causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool))         # (T,T)
    return pad_mask & causal_mask.unsqueeze(0).unsqueeze(0)              # (B,1,T,T)


# ===========================================================================
# Dataset: C1–C4  (BPE tokenization)
# ===========================================================================

class TokenizedDataset(Dataset):
    """
    Seq2Seq dataset for configs C1–C4.
    Encoder input: BPE-tokenised binary cipher string.
    Decoder input/output: BPE-tokenised English plaintext.
    """

    def __init__(
        self,
        ciphers:          List[str],
        plains:           List[str],
        cipher_tokenizer: BPETokenizer,
        plain_tokenizer:  BPETokenizer,
        max_len:          int = 1280,
    ):
        self.ciphers    = ciphers
        self.plains     = plains
        self.cipher_tok = cipher_tokenizer
        self.plain_tok  = plain_tokenizer
        self.max_len    = max_len

    def __len__(self) -> int:
        return len(self.ciphers)

    def __getitem__(self, idx: int) -> Dict:
        # ------------------------------------------------------------------
        # EXACT SOURCE/TARGET ALIGNMENT
        #
        # The cipher is plain[t] XOR key[t mod 8], serialised as 8 binary
        # characters per plaintext byte. Sequence-level BPE over {0,1}
        # compresses to only ~3.7 bits/token, so a mean cipher line needs
        # ~1215 tokens. Truncating the ENCODER at max_len=256 while leaving
        # the DECODER target at full length asked the model to produce a
        # whole sentence from ~20% of the ciphertext -- for most target
        # tokens the corresponding input bits were simply absent.
        #
        # Fix: keep the first (max_len - 2) cipher tokens, measure how many
        # BITS they actually cover (each BPE token IS a bit-string, so this
        # is exact and per-line), and truncate the plaintext to exactly the
        # bytes those bits encode. Source and target now describe the same
        # span on every single example.
        #
        # The plaintext is pure ASCII (verified: 0/5000 lines contain a
        # non-ASCII character), so one character == one UTF-8 byte and
        # slicing by character is safe.
        # ------------------------------------------------------------------
        enc_toks = self.cipher_tok._tokenize_word(self.ciphers[idx])
        enc_toks = enc_toks[:max(1, self.max_len - 2)]      # room for BOS/EOS

        n_bits  = sum(len(t) for t in enc_toks)
        n_bytes = n_bits // 8                               # 8 bits per char

        unk = self.cipher_tok.vocab[self.cipher_tok.UNK]
        enc_ids = ([self.cipher_tok.bos_id]
                   + [self.cipher_tok.vocab.get(t, unk) for t in enc_toks]
                   + [self.cipher_tok.eos_id])

        dec_ids = self.plain_tok.encode(self.plains[idx][:n_bytes],
                                        add_special=True)

        enc_ids = enc_ids[:self.max_len]
        dec_ids = dec_ids[:self.max_len + 1]  # +1 so shift still has max_len tokens

        return {
            'encoder_input': torch.tensor(enc_ids,       dtype=torch.long),
            'decoder_input': torch.tensor(dec_ids[:-1],  dtype=torch.long),  # <bos> … last-1
            'labels':        torch.tensor(dec_ids[1:],   dtype=torch.long),  # first+1 … <eos>
        }

    def collate_fn(self, batch: List[Dict]) -> Dict:
        enc_pad = self.cipher_tok.pad_id
        dec_pad = self.plain_tok.pad_id

        enc_inputs = pad_seq([b['encoder_input'] for b in batch], enc_pad)
        dec_inputs = pad_seq([b['decoder_input'] for b in batch], dec_pad)
        labels     = pad_seq([b['labels']        for b in batch], -100)

        enc_mask = (enc_inputs != enc_pad).unsqueeze(1).unsqueeze(2)  # (B,1,1,S)
        dec_mask = _make_causal_mask(dec_inputs, dec_pad)             # (B,1,T,T)

        return dict(
            encoder_input=enc_inputs,
            decoder_input=dec_inputs,
            labels=labels,
            encoder_mask=enc_mask,
            decoder_mask=dec_mask,
        )


# ===========================================================================
# Dataset: C5  (BLT / byte-level, no tokenizer)
# ===========================================================================

class ByteDataset(Dataset):
    """
    Raw byte-level dataset for config C5 (BLT).
    Cipher : binary string → groups of 8 bits → byte value 0-255.
    Plain  : UTF-8 bytes (0-255).
    Special tokens: PAD=256, BOS=257, EOS=258.
    """

    PAD_ID   = 256
    BOS_ID   = 257
    EOS_ID   = 258
    VOCAB_SIZE = 259  # 256 byte values + 3 specials

    def __init__(self, ciphers: List[str], plains: List[str], max_len: int = 1280):
        self.ciphers = ciphers
        self.plains  = plains
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.ciphers)

    @staticmethod
    def _bits_to_bytes(bits: str) -> List[int]:
        return [int(bits[i:i+8], 2) for i in range(0, len(bits) - 7, 8)]

    def __getitem__(self, idx: int) -> Dict:
        enc_ids = [self.BOS_ID] + self._bits_to_bytes(self.ciphers[idx]) + [self.EOS_ID]
        dec_ids = [self.BOS_ID] + list(self.plains[idx].encode('utf-8'))  + [self.EOS_ID]

        enc_ids = enc_ids[:self.max_len]
        dec_ids = dec_ids[:self.max_len + 1]

        return {
            'encoder_input': torch.tensor(enc_ids,      dtype=torch.long),
            'decoder_input': torch.tensor(dec_ids[:-1], dtype=torch.long),
            'labels':        torch.tensor(dec_ids[1:],  dtype=torch.long),
        }

    def collate_fn(self, batch: List[Dict]) -> Dict:
        enc_inputs = pad_seq([b['encoder_input'] for b in batch], self.PAD_ID)
        dec_inputs = pad_seq([b['decoder_input'] for b in batch], self.PAD_ID)
        labels     = pad_seq([b['labels']        for b in batch], -100)

        enc_mask = (enc_inputs != self.PAD_ID).unsqueeze(1).unsqueeze(2)
        dec_mask = _make_causal_mask(dec_inputs, self.PAD_ID)

        return dict(
            encoder_input=enc_inputs,
            decoder_input=dec_inputs,
            labels=labels,
            encoder_mask=enc_mask,
            decoder_mask=dec_mask,
        )


# ===========================================================================
# Utility: padding
# ===========================================================================

def pad_seq(tensors: List[torch.Tensor], pad_val: int) -> torch.Tensor:
    return torch.nn.utils.rnn.pad_sequence(
        tensors, batch_first=True, padding_value=pad_val
    )


# ===========================================================================
# Tokenizer builder (train or load from cache)
# ===========================================================================

def build_tokenizers(
    train_ciphers:    List[str],
    train_plains:     List[str],
    vocab_size:       int = 2000,
    tokenizer_dir:    Optional[str] = None,
) -> Tuple[BPETokenizer, BPETokenizer]:
    """
    Returns (cipher_tokenizer, plain_tokenizer).
    If tokenizer_dir is given and saved files exist, loads them instead of retraining.
    """
    cipher_path = os.path.join(tokenizer_dir, 'cipher_bpe.json') if tokenizer_dir else None
    plain_path  = os.path.join(tokenizer_dir, 'plain_bpe.json')  if tokenizer_dir else None

    if cipher_path and os.path.exists(cipher_path) and os.path.exists(plain_path):
        return BPETokenizer.load(cipher_path), BPETokenizer.load(plain_path)

    # Cipher tokenizer: sequence-level BPE on binary strings
    print("\n[BPE] Training cipher tokenizer (sequence-level)...")
    cipher_tok = BPETokenizer(vocab_size=vocab_size, word_level=False)
    cipher_tok.train(train_ciphers)

    # Plain tokenizer: word-level BPE on English text
    print("\n[BPE] Training plain tokenizer (word-level)...")
    plain_tok = BPETokenizer(vocab_size=vocab_size, word_level=True)
    plain_tok.train(train_plains)

    if tokenizer_dir:
        os.makedirs(tokenizer_dir, exist_ok=True)
        cipher_tok.save(cipher_path)
        plain_tok.save(plain_path)

    return cipher_tok, plain_tok


# ===========================================================================
# Main entry-point: get_dataloaders()
# ===========================================================================

def get_dataloaders(
    data_dir:         str,
    config:           str  = 'C1',
    vocab_size:       int  = 2000,
    max_len:          int  = 1280,
    batch_size:       int  = 32,
    num_workers:      int  = 4,
    tokenizer_dir:    Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Single entry-point called by train.py.

    Returns
    -------
    train_loader, val_loader, test_loader, metadata_dict
    metadata_dict contains enc_vocab_size, dec_vocab_size, pad ids, and
    optionally the tokenizer objects (needed for decoding during eval).
    """
    ciphers, plains = load_raw_data(data_dir)
    (tr_c, tr_p), (va_c, va_p), (te_c, te_p) = split_data(ciphers, plains)

    if config == 'C5':
        tr_ds = ByteDataset(tr_c, tr_p, max_len)
        va_ds = ByteDataset(va_c, va_p, max_len)
        te_ds = ByteDataset(te_c, te_p, max_len)
        collate_fn = tr_ds.collate_fn
        meta = dict(
            enc_vocab_size=ByteDataset.VOCAB_SIZE,
            dec_vocab_size=ByteDataset.VOCAB_SIZE,
            enc_pad_id=ByteDataset.PAD_ID,
            dec_pad_id=ByteDataset.PAD_ID,
            # Publishing these makes meta.get('dec_bos_id', <default>) in the
            # eval scripts resolve to the REAL ids instead of the default.
            dec_bos_id=ByteDataset.BOS_ID,
            dec_eos_id=ByteDataset.EOS_ID,
            enc_bos_id=ByteDataset.BOS_ID,
            enc_eos_id=ByteDataset.EOS_ID,
            config=config,
        )
    else:
        cipher_tok, plain_tok = build_tokenizers(tr_c, tr_p, vocab_size, tokenizer_dir)
        tr_ds = TokenizedDataset(tr_c, tr_p, cipher_tok, plain_tok, max_len)
        va_ds = TokenizedDataset(va_c, va_p, cipher_tok, plain_tok, max_len)
        te_ds = TokenizedDataset(te_c, te_p, cipher_tok, plain_tok, max_len)
        collate_fn = tr_ds.collate_fn
        meta = dict(
            enc_vocab_size=len(cipher_tok),
            dec_vocab_size=len(plain_tok),
            enc_pad_id=cipher_tok.pad_id,
            dec_pad_id=plain_tok.pad_id,
            dec_bos_id=plain_tok.bos_id,
            dec_eos_id=plain_tok.eos_id,
            enc_bos_id=cipher_tok.bos_id,
            enc_eos_id=cipher_tok.eos_id,
            cipher_tokenizer=cipher_tok,
            plain_tokenizer=plain_tok,
            # alias so that meta['plain_tok'] (used by evaluate.py) also works
            plain_tok=plain_tok,
            config=config,
        )

    def _loader(ds, shuffle):
        return DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, collate_fn=collate_fn,
            pin_memory=True,
        )

    return _loader(tr_ds, True), _loader(va_ds, False), _loader(te_ds, False), meta


# ===========================================================================
# Quick sanity-check  (python src/dataset.py)
# ===========================================================================

if __name__ == '__main__':
    import sys
    DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else 'Dataset_A1'
    TOK_DIR  = sys.argv[2] if len(sys.argv) > 2 else 'outputs/tokenizers'

    print("=" * 60)
    print("Sanity check — TokenizedDataset (C1)")
    print("=" * 60)
    tr, va, te, meta = get_dataloaders(
        DATA_DIR, config='C1', vocab_size=2000, max_len=256,
        batch_size=4, num_workers=0, tokenizer_dir=TOK_DIR,
    )
    batch = next(iter(tr))
    print(f"encoder_input : {batch['encoder_input'].shape}")
    print(f"decoder_input : {batch['decoder_input'].shape}")
    print(f"labels        : {batch['labels'].shape}")
    print(f"encoder_mask  : {batch['encoder_mask'].shape}")
    print(f"decoder_mask  : {batch['decoder_mask'].shape}")
    print(f"enc_vocab_size: {meta['enc_vocab_size']}")
    print(f"dec_vocab_size: {meta['dec_vocab_size']}")

    # Roundtrip test
    plain_tok = meta['plain_tokenizer']
    sample_plain = "Hello world this is a test"
    ids = plain_tok.encode(sample_plain)
    decoded = plain_tok.decode(ids)
    print(f"\nRoundtrip test:")
    print(f"  Original : '{sample_plain}'")
    print(f"  Decoded  : '{decoded}'")
    print(f"  Match    : {sample_plain.strip() == decoded.strip()}")

    print("\n" + "=" * 60)
    print("Sanity check — ByteDataset (C5)")
    print("=" * 60)
    tr5, va5, te5, meta5 = get_dataloaders(
        DATA_DIR, config='C5', max_len=256, batch_size=4, num_workers=0,
    )
    batch5 = next(iter(tr5))
    print(f"encoder_input : {batch5['encoder_input'].shape}")
    print(f"decoder_input : {batch5['decoder_input'].shape}")
    print(f"enc_vocab_size: {meta5['enc_vocab_size']}")
    print("All checks passed!")
