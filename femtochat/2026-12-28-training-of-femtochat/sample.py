"""Sampling from the toy model: the other half of a training run."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# model.py lives with the implementation post, which documents the architecture
# this samples from. Scripts here are run by path, so the sibling folder has to
# go on sys.path before the import.
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parent.parent
        / "2026-12-27-implementation-of-femtochat"
    ),
)
from model import GPT, GPTConfig

# tokenizer.py lives with the TinyStories post, which documents the corpus
# format these bins are written in. Scripts here are run by path, so the
# sibling folder has to go on sys.path before the import.
sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "2026-12-23-the-tinystories-corpus")
)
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
    # cache is deferred, and at ctx 128 this is imperceptible.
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
            ids.append(int(torch.multinomial(probs, num_samples=1).item()))

    return tokenizer.decode(ids)


def sample_now(
    model: GPT,
    tokenizer: WordTokenizer,
    prompt: str = "Once upon a time",
    max_new_tokens: int = 100,
) -> str:
    """One sample from the model as it currently stands."""
    # Dropout off for the sample, then straight back to training.
    model.eval()
    sample = generate(model, tokenizer, prompt, max_new_tokens)
    model.train()
    return sample


if __name__ == "__main__":
    # A small tokenizer and an untrained model, so the text is noise: this
    # checks the sampling path runs end to end, not what it says.
    corpus = [
        "Once upon a time there was a little girl named Lily.",
        "Every morning she walked down the winding path to the wide river.",
    ]
    tokenizer = WordTokenizer.build(corpus, vocab_size=64)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        ctx_len=64,
        emb_dim=8,
        n_heads=2,
        n_layers=4,
    )
    print(sample_now(GPT(config), tokenizer, max_new_tokens=20))
