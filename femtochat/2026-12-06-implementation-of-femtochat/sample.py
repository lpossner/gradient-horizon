"""Sampling from the toy model: what a training run prints from it.

train.py holds the data preparation and the training loop; generation is the
other half of a run and lives here. `generate` is the naive decoder — one
full forward per token, no KV cache — and `sample_now` wraps it in the
eval-mode switch the training loop would otherwise have to own.
"""

import torch
import torch.nn.functional as F
from model import GPT
from tokenizer import WordTokenizer


def generate(
    model: GPT,
    tokenizer: WordTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 40,
) -> str:
    # The model cannot forward a zero-length sequence, so an empty prompt is an
    # error rather than a silently empty result.
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("Prompt must encode to at least one token.")

    # Naive and O(T^2) per token: every step re-forwards the whole prefix. A KV
    # cache is deferred to a later stage, and at ctx 128 this is imperceptible.
    device = next(model.parameters()).device
    ctx_len = model.config.ctx_len
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # pos_emb is a fixed-size nn.Embedding(ctx_len, emb_dim), so a
            # sequence longer than ctx_len has no position to sit in.
            if len(ids) > ctx_len:
                break
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(x)[0, -1] / temperature
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                cutoff = torch.topk(logits, k).values[-1]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            ids.append(torch.multinomial(probs, num_samples=1).item())

    return tokenizer.decode(ids)


def sample_now(
    model: GPT,
    tokenizer: WordTokenizer,
    prompt: str = "Once upon a time",
    max_new_tokens: int = 100,
) -> str:
    """One sample from the model as it currently stands."""
    # Dropout off for the sample, then straight back to training: the next
    # iteration assumes the model is in train mode.
    model.eval()
    sample = generate(model, tokenizer, prompt, max_new_tokens)
    model.train()
    return sample
