"""
src/part3/decoding.py — Decoding strategies for Part 3.

Model: EleutherAI/Pythia-160M (loaded from HuggingFace)
Constraint: model.generate() is BANNED. Use model.forward() ONLY.

All strategies call model(...) to get logits, then implement their own
token-selection logic on top.

We deliberately do NOT use a KV cache: every step re-feeds the whole prefix. For a
160M model and <= 150 tokens the GPU is kernel-launch bound anyway, it keeps the code
short and framework-version independent, and it makes the cost model for the report
easy to state (see `beam_search_decode`).
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_name: str = "EleutherAI/pythia-160m", device=None, revision: str = "main"):
    """Load Pythia-160M tokenizer and model."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[model] Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=torch.float32)
    model = model.to(device)
    model.eval()

    # Pythia doesn't have a pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[model] Loaded. Vocab size: {tokenizer.vocab_size}")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Helper: get next-token logits via model.forward()
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """
    Run one forward pass and return logits for the LAST token position.

    Args:
        model:     HuggingFace CausalLM (Pythia-160M).
        input_ids: (1, T) tensor of token ids.

    Returns:
        logits: (vocab_size,) — unnormalized scores for the next token (float32).
    """
    outputs = model(input_ids=input_ids)
    # outputs.logits shape: (1, T, vocab_size)
    return outputs.logits[0, -1, :].float()   # last token's logits


def _decode_loop(model, tokenizer, prompt_ids, max_new_tokens, select_fn):
    """
    Shared autoregressive loop: logits -> select_fn(logits) -> next token id -> append.
    Stops at EOS (not included in the output) or after max_new_tokens.
    """
    eos = tokenizer.eos_token_id
    ids = prompt_ids
    generated = []
    for _ in range(max_new_tokens):
        logits = get_logits(model, ids)                       # (V,)
        nxt = int(select_fn(logits))
        if eos is not None and nxt == eos:
            break
        generated.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], dtype=ids.dtype, device=ids.device)], dim=1)
    return generated


# ---------------------------------------------------------------------------
# Strategy 1: Greedy Decoding
# ---------------------------------------------------------------------------

def greedy_decode(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 100,
    device=None,
) -> list:
    """
    Greedy decoding: always select the token with the highest logit.
    Deterministic, fast, but can fall into repetition loops: it never takes a
    locally-worse token that would lead to a better continuation.

    Args:
        prompt_ids:     (1, T_prompt) input token ids.
        max_new_tokens: How many new tokens to generate.

    Returns:
        List of generated token ids (not including prompt).
    """
    prompt_ids = prompt_ids.to(device) if device is not None else prompt_ids
    return _decode_loop(model, tokenizer, prompt_ids, max_new_tokens, lambda lg: lg.argmax())


# ---------------------------------------------------------------------------
# Strategy 2: Top-k Sampling
# ---------------------------------------------------------------------------

def _sample_topk(logits: torch.Tensor, k: int, temperature: float):
    logits = logits / max(temperature, 1e-5)                  # <1 sharper, >1 flatter
    k = min(k, logits.numel())
    top_vals, top_idx = torch.topk(logits, k)                 # keep only the k best tokens
    probs = F.softmax(top_vals, dim=-1)                       # renormalise over those k
    choice = torch.multinomial(probs, num_samples=1)
    return top_idx[choice]


def topk_decode(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 100,
    k: int = 50,
    temperature: float = 1.0,
    device=None,
) -> list:
    """
    Top-k sampling: sample from the k highest-probability tokens.

    Args:
        k:           Number of top tokens to keep before sampling.
        temperature: Divide logits by temperature before softmax.
                     temperature < 1 -> sharper; temperature > 1 -> flatter.

    Returns:
        List of generated token ids.
    """
    prompt_ids = prompt_ids.to(device) if device is not None else prompt_ids
    return _decode_loop(model, tokenizer, prompt_ids, max_new_tokens,
                        lambda lg: _sample_topk(lg, k, temperature))


# ---------------------------------------------------------------------------
# Strategy 3: Top-p (Nucleus) Sampling
# ---------------------------------------------------------------------------

def _sample_topp(logits: torch.Tensor, p: float, temperature: float):
    logits = logits / max(temperature, 1e-5)
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    # drop a token if the probability mass BEFORE it already reaches p
    # (=> the smallest set whose mass >= p is kept, and the top-1 token is always kept)
    remove = (cum - probs) >= p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    probs = F.softmax(sorted_logits, dim=-1)
    choice = torch.multinomial(probs, num_samples=1)
    return sorted_idx[choice]


def topp_decode(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 100,
    p: float = 0.9,
    temperature: float = 1.0,
    device=None,
) -> list:
    """
    Top-p (nucleus) sampling: sample from the smallest set of tokens
    whose cumulative probability reaches p. Unlike top-k the size of the candidate set
    adapts to the model's confidence (few tokens when sure, many when uncertain).

    Args:
        p:           Nucleus probability threshold (e.g., 0.9 means top-90%).
        temperature: Scaling factor on logits.

    Returns:
        List of generated token ids.
    """
    prompt_ids = prompt_ids.to(device) if device is not None else prompt_ids
    return _decode_loop(model, tokenizer, prompt_ids, max_new_tokens,
                        lambda lg: _sample_topp(lg, p, temperature))


# ---------------------------------------------------------------------------
# Strategy 4: Beam Search
# ---------------------------------------------------------------------------

@torch.no_grad()
def beam_search_decode(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 100,
    beam_width: int = 4,
    device=None,
    length_penalty: float = 1.0,
) -> list:
    """
    Beam search: maintain beam_width candidate sequences at each step,
    selecting the globally most probable continuations.

    Algorithm (per step)
      1. run the model on all active beams as ONE batch -> log-probs (n_beams, V)
      2. candidate score = beam score + log p(token); flatten to (n_beams * V,)
      3. take the best 2*B candidates; a candidate that ends with EOS and ranks within
         the top B is a FINISHED hypothesis (stored with a length-normalised score);
         the other candidates fill the next B active beams
      4. stop when B hypotheses have finished (or max_new_tokens is reached)
    Finished hypotheses are compared with  score / length**length_penalty  (without it
    beam search prefers short outputs, because every extra token adds a negative log-prob).

    Args:
        beam_width: Number of beams (1 = equivalent to greedy).

    Returns:
        List of token ids for the best beam (not including prompt, EOS removed).

    Cost: each step = one forward pass over B sequences of length T+t
          (batched, so latency grows sub-linearly in B on a GPU until it saturates)
          + one top-k over B*V scores.  Total  O(max_new_tokens * B * (T+t) * model_cost)
          FLOPs  ->  linear in beam width.  Memory O(B * (T+t)) for sequences + B*V for scores.
    """
    eos = tokenizer.eos_token_id
    B = beam_width
    prompt = prompt_ids.to(device) if device is not None else prompt_ids
    dev = prompt.device

    beams = torch.empty((1, 0), dtype=prompt.dtype, device=dev)   # generated tokens of each active beam
    scores = torch.zeros(1, device=dev)                           # cumulative log-prob of each active beam
    finished = []                                                 # (normalised score, token list)

    for _ in range(max_new_tokens):
        n = beams.size(0)
        seqs = torch.cat([prompt.expand(n, -1), beams], dim=1)    # (n, T + t)
        logits = model(input_ids=seqs).logits[:, -1, :].float()   # (n, V)
        logp = F.log_softmax(logits, dim=-1)
        V = logp.size(-1)

        cand = (scores.unsqueeze(1) + logp).reshape(-1)           # (n*V,)
        top_scores, top_idx = torch.topk(cand, min(2 * B, cand.numel()))
        src_beam = (top_idx // V).tolist()
        tok = (top_idx % V).tolist()
        sc = top_scores.tolist()

        keep_src, keep_tok, keep_sc = [], [], []
        for rank, (s, bi, tk) in enumerate(zip(sc, src_beam, tok)):
            if eos is not None and tk == eos:
                if rank < B:                                      # only well-ranked EOS candidates finish
                    toks = beams[bi].tolist()
                    finished.append((s / ((len(toks) + 1) ** length_penalty), toks))
            elif len(keep_src) < B:
                keep_src.append(bi); keep_tok.append(tk); keep_sc.append(s)

        if len(finished) >= B or not keep_src:
            break
        beams = torch.cat([beams[keep_src],
                           torch.tensor(keep_tok, dtype=beams.dtype, device=dev).unsqueeze(1)], dim=1)
        scores = torch.tensor(keep_sc, device=dev)

    if len(finished) < B:                                         # budget exhausted: active beams compete too
        for bi in range(beams.size(0)):
            toks = beams[bi].tolist()
            if toks:
                finished.append((float(scores[bi]) / (len(toks) ** length_penalty), toks))

    if not finished:
        return []
    return max(finished, key=lambda x: x[0])[1]


# ---------------------------------------------------------------------------
# Unified generation interface
# ---------------------------------------------------------------------------

def generate_ids(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    strategy: str,
    max_new_tokens: int = 100,
    device=None,
    **kwargs,
) -> list:
    """Same as `generate` but returns the generated token ids."""
    if device is not None:
        prompt_ids = prompt_ids.to(device)

    if strategy == "greedy":
        return greedy_decode(model, tokenizer, prompt_ids, max_new_tokens, device)
    if strategy == "topk":
        return topk_decode(model, tokenizer, prompt_ids, max_new_tokens,
                           k=kwargs.get("k", 50), temperature=kwargs.get("temperature", 1.0), device=device)
    if strategy == "topp":
        return topp_decode(model, tokenizer, prompt_ids, max_new_tokens,
                           p=kwargs.get("p", 0.9), temperature=kwargs.get("temperature", 1.0), device=device)
    if strategy == "beam":
        return beam_search_decode(model, tokenizer, prompt_ids, max_new_tokens,
                                  beam_width=kwargs.get("beam_width", 4), device=device,
                                  length_penalty=kwargs.get("length_penalty", 1.0))
    raise ValueError(f"Unknown strategy: {strategy}")


def generate(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    strategy: str,
    max_new_tokens: int = 100,
    device=None,
    **kwargs,
) -> str:
    """
    Generate text using the specified strategy.

    Args:
        strategy: "greedy", "topk", "topp", or "beam".
        **kwargs: Strategy-specific params (k, p, beam_width, temperature).

    Returns:
        Generated text string (decoded, not including prompt).
    """
    token_ids = generate_ids(model, tokenizer, prompt_ids, strategy, max_new_tokens, device, **kwargs)
    return tokenizer.decode(token_ids, skip_special_tokens=True)