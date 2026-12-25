"""An n-gram count table written to be read: plain counters over tuple keys."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Self

import numpy as np

LAMBDA_CANDIDATES = (0.5, 0.7, 0.85, 0.95, 0.99, 0.999)

SCRIPT_DIR = Path(__file__).resolve().parent
# The corpus is shared by every post and lives beside the post folders, not
# inside one.
INPUT_DIR = Path(os.environ.get("FEMTOCHAT_INPUT_DIR", SCRIPT_DIR.parent / "input"))
DATA_DIR = INPUT_DIR / "tinystories-dataset"


def load_tokens(split: str) -> np.memmap:
    return np.memmap(DATA_DIR / f"{split}.bin", dtype=np.uint16, mode="r")


def _as_token_list(tokens) -> list[int]:
    """The stream as plain ints, whatever it arrived as.

    `.tolist()` is what keeps every key below a tuple of int: np.uint16 hashes
    equal to an int but boxes slowly, and mixing the two in one dict is a trap.
    """
    return tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)


class NGramTable:
    """Interpolated n-gram probabilities over a fitted count table."""

    order: int
    lam: float
    k: float
    vocab_size: int
    counts: dict[int, Counter]

    def __init__(
        self, order: int, vocab_size: int, lam: float = 0.5, k: float = 0.1
    ) -> None:
        if order < 1:
            raise ValueError(f"order must be at least 1, got {order}")
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f"lam must be in [0, 1], got {lam}")
        # At lam 1 there is no backoff, so a history the corpus never contained
        # leaves p at exactly zero and the log of it is undefined. The packed
        # table in femtochat/_archive/scripts accepts it and returns an inf
        # table; refusing beats a crash.
        if lam == 1.0 and order > 1:
            raise ValueError(
                f"lam must be below 1 at order {order}, got {lam}: "
                "an unseen history would have probability zero"
            )
        self.order = order
        self.lam = lam
        self.k = k
        self.vocab_size = vocab_size
        self.counts = {}

    def fit(self, tokens) -> Self:
        # zip(*slices) walks the stream once per order, one tuple per position:
        # the whole of what this file's speed buys.
        tokens = _as_token_list(tokens)
        self.counts = {
            n: Counter(zip(*(tokens[i:] for i in range(n))))
            for n in range(1, self.order + 1)
        }
        return self

    def logprob(self, tokens) -> list[float]:
        """log p(w_t | history), one value per position past the first window."""
        tokens = _as_token_list(tokens)
        if len(tokens) < self.order:
            raise ValueError(f"need at least {self.order} tokens, got {len(tokens)}")

        # The bottom of the chain, and the only level needing smoothing. V is
        # the vocabulary's size, not the number of distinct tokens the stream
        # happened to contain.
        total = self.counts[1].total()
        denominator_total = total + self.k * self.vocab_size

        out = []
        for i in range(self.order - 1, len(tokens)):
            target = (tokens[i],)
            p = (self.counts[1][target] + self.k) / denominator_total
            for n in range(2, self.order + 1):
                history = tuple(tokens[i - n + 1 : i])
                seen = self.counts[n - 1][history]
                # An unseen history has no maximum-likelihood estimate, so the
                # numerator is zero -- but the lower order still loses weight.
                p_ml = self.counts[n][history + target] / seen if seen else 0.0
                p = self.lam * p_ml + (1.0 - self.lam) * p
            out.append(math.log(p))
        return out

    def cross_entropy(self, tokens) -> float:
        """Mean negative log-probability, in nats per token."""
        scores = self.logprob(tokens)
        return -sum(scores) / len(scores)


def tune_lambda(
    order: int, train, holdout_frac: float, k: float, vocab_size: int
) -> float:
    """The interpolation weight that scores best on a held-out slice of *train*."""
    cut = int(len(train) * (1.0 - holdout_frac))
    table = NGramTable(order, k=k, vocab_size=vocab_size).fit(train[:cut])
    holdout = train[cut:]

    def score(lam: float) -> float:
        table.lam = lam
        return table.cross_entropy(holdout)

    return min(LAMBDA_CANDIDATES, key=score)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score a readable n-gram table on TinyStories."
    )
    parser.add_argument("--order", type=int, default=3, help="n-gram order")
    parser.add_argument(
        "--lam",
        type=float,
        default=None,
        help="interpolation weight; tuned on a train holdout if omitted",
    )
    parser.add_argument(
        "--holdout",
        type=float,
        default=0.1,
        help="fraction of train held back to tune --lam",
    )
    parser.add_argument(
        "--k", type=float, default=0.1, help="add-k smoothing at the unigram level"
    )
    parser.add_argument("--split", default="val", help="which split to score")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="cap the scored stream (for quick runs)",
    )
    parser.add_argument(
        "--fit-tokens",
        type=int,
        default=None,
        help="cap the fitted stream; default is the whole train split",
    )
    parser.add_argument(
        "--sweep", action="store_true", help="score every order from 1 to --order"
    )
    args = parser.parse_args()

    # The vocabulary the bins were built at. A missing file already names itself
    # through read_text, so only the two ways a present file can fail to hold a
    # vocabulary are caught here; both would otherwise raise without a path.
    vocab_path = DATA_DIR / "vocab.json"
    try:
        vocab = json.loads(vocab_path.read_text())["vocab"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise ValueError(
            f"cannot read a vocabulary from {vocab_path} ({exc}); "
            "run train.py to build the bins first"
        ) from exc
    vocab_size = len(vocab)
    train = load_tokens("train")
    if args.fit_tokens:
        train = train[: args.fit_tokens]
    scored = load_tokens(args.split)
    if args.max_tokens:
        scored = scored[: args.max_tokens]

    orders = range(1, args.order + 1) if args.sweep else [args.order]
    print(f"bins {DATA_DIR}")
    print(
        f"fitted on train ({len(train):,} tokens), "
        f"scored on {args.split} ({len(scored):,} tokens)"
    )
    print(f"vocabulary size {vocab_size}, k={args.k}\n")
    print(f"{'order':>5}  {'lam':>6}  {'cross-entropy':>13}  {'perplexity':>10}")
    for order in orders:
        if args.lam is not None:
            lam = args.lam
        elif order == 1:
            lam = 1.0  # nothing below the unigram to interpolate with
        else:
            lam = tune_lambda(order, train, args.holdout, args.k, vocab_size)
        table = NGramTable(order, lam=lam, k=args.k, vocab_size=vocab_size).fit(train)
        ce = table.cross_entropy(scored)
        print(f"{order:>5}  {lam:>6.3f}  {ce:>13.4f}  {math.exp(ce):>10.1f}")


if __name__ == "__main__":
    main()
