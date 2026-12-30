"""Score every trained checkpoint over the whole validation split."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
# model.py lives with the implementation post, which documents the architecture
# these checkpoints hold. Scripts here are run by path, so the sibling folder
# has to go on sys.path before the import.
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parent.parent
        / "2026-12-27-implementation-of-femtochat"
    ),
)
from model import GPT, GPTConfig

from train import (
    BATCH_SIZE,
    CONFIGS,
    CTX_LEN,
    DEVICE,
    DROP_RATE,
    INPUT_DIR,
    OUTPUT_DIR,
)

# Which corpus each run's bins were built from, relative to femtochat/input. The
# V=4000 arms tokenize the same stories into different bytes, so they are scored
# on their own val stream; "" is the shared 200,000-story corpus.
CORPUS = {
    "baseline": "",
    "params": "",
    "scaling-v1000": "",
    "vocab": "v4000",
    "both": "v4000",
    "scaling-v4000": "v4000",
    "scaling-530k": "v1000-530k",
    "scaling-620k": "v1000-620k",
}
assert set(CORPUS) == set(CONFIGS), (
    "a config has no corpus: " f"{sorted(set(CONFIGS) - set(CORPUS))}"
)

# The baseline predates the per-label checkpoint names.
CHECKPOINT = {"baseline": "ckpt.pt"}

# train.py scores one batch of this many tokens, drawn once. The last column
# below is what that estimate's standard error would be, so a run-to-run
# difference can be read against it.
BATCH_TOKENS = BATCH_SIZE * CTX_LEN


def val_tokens(label: str) -> np.memmap:
    path = INPUT_DIR / CORPUS[label] / "tinystories-dataset" / "val.bin"
    return np.memmap(path, dtype=np.uint16, mode="r")


def score(model: GPT, tokens: np.memmap) -> tuple[float, float, float]:
    """Nats per token over every window of the split, and two standard errors.

    The windows tile the split without overlapping and none is sampled, so the
    same tokens are scored for every run. Returns the mean, that mean's standard
    error, and the standard error a one-batch estimate from the same tokens
    would carry.
    """
    usable = (len(tokens) - 1) // CTX_LEN * CTX_LEN
    windows = np.arange(usable).reshape(-1, CTX_LEN)
    total = total_sq = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for head in range(0, len(windows), BATCH_SIZE):
            chunk = windows[head : head + BATCH_SIZE]
            x = torch.from_numpy(tokens[chunk].astype(np.int64)).to(DEVICE)
            y = torch.from_numpy(tokens[chunk + 1].astype(np.int64)).to(DEVICE)
            logits = model(x)
            losses = F.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1), reduction="none"
            )
            total += losses.sum().item()
            total_sq += (losses**2).sum().item()
            count += losses.numel()
    mean = total / count
    # Per-token losses are not normal, but the mean over millions of them is;
    # clamping keeps a rounding error from making the root complex.
    variance = max(total_sq / count - mean * mean, 0.0)
    return mean, math.sqrt(variance / count), math.sqrt(variance / BATCH_TOKENS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        choices=list(CONFIGS),
        default=None,
        help="score one run; with no flag, every checkpoint",
    )
    args = parser.parse_args()

    labels = [args.run] if args.run else list(CONFIGS)
    print(
        f"{'run':16s} {'tokens':>10s} {'nats/token':>11s} "
        f"{'se':>7s} {'se(8192)':>9s}"
    )
    for label in labels:
        preset = CONFIGS[label]
        model = GPT(
            GPTConfig(
                vocab_size=preset.vocab_size,
                ctx_len=CTX_LEN,
                emb_dim=preset.emb_dim,
                n_heads=preset.n_heads,
                n_layers=preset.n_layers,
                drop_rate=DROP_RATE,
            )
        ).to(DEVICE)
        checkpoint = OUTPUT_DIR / CHECKPOINT.get(label, f"{label}.pt")
        state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
        tokens = val_tokens(label)
        mean, stderr, single = score(model, tokens)
        print(
            f"{label:16s} {len(tokens):>10,} {mean:>11.4f} "
            f"{stderr:>7.4f} {single:>9.4f}"
        )
        del model, state


if __name__ == "__main__":
    main()
