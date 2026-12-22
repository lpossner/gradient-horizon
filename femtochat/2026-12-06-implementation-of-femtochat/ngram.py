"""An n-gram count table: the baseline the transformer has to beat.

For order n it estimates p(w_t | w_{t-n+1..t-1}) by counting how often that
history was followed by that word. No parameters to train, no gradients, and
no notion that two words might be similar — but it is exact where the
transformer is approximate, and at this model size it wins.

Reads the same tokenized bins train.py trains on, so its cross-entropy is
directly comparable to the transformer's val/loss. Both are nats per token.

    femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/ngram.py --sweep
"""

import argparse
import json
import os
from pathlib import Path
from typing import NamedTuple, Self

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = Path(os.environ.get("FEMTOCHAT_INPUT_DIR", SCRIPT_DIR.parent / "input"))
DATA_DIR = INPUT_DIR / "TinyStories"


def vocab_size_from_bins() -> int:
    """The vocabulary the bins in DATA_DIR were built at.

    Keys are packed as base-V numerals, so the table's arithmetic only works
    if it uses the same V the tokens were encoded with. train.py's prepare()
    writes vocab.json beside train.bin/val.bin, so reading it back is the only
    way to know that V rather than guessing it.
    """
    path = DATA_DIR / "vocab.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run train.py to build the bins first"
        )
    return len(json.loads(path.read_text())["vocab"])


def max_order_for(vocab_size: int) -> int:
    """The largest order whose key table fits the platform integer.

    The constraint is numpy's, not the key range's: ravel_multi_index refuses
    dims whose product exceeds intp max, i.e. V**n <= 2**63 - 1 on intp=int64.
    That binds exactly at the powers of two, and it is generous otherwise:
    order 6 is legal to V=1448, order 5 to V=6208, order 4 to V=55108. So order
    6 is fine at today's V=1000; only at V=4000 does the cap drop to 5.

    The loop is integers on purpose: the float shortcut 63 // log2(V) rounds
    the wrong way at a power of two, because float(2**63 - 1) rounds up to
    2**63, leaving log2 at 63.0 and V=512 wrongly at order 7.
    """
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be at least 2, got {vocab_size}")
    order = 0
    while vocab_size ** (order + 1) <= 2**63 - 1:
        order += 1
    return order


def load_tokens(split: str) -> np.memmap:
    """The tokenized split as a uint16 memmap, the same file train.py reads."""
    return np.memmap(DATA_DIR / f"{split}.bin", dtype=np.uint16, mode="r")


class Counts(NamedTuple):
    """Sorted integer keys, with how often each was seen in parallel."""

    keys: np.ndarray
    counts: np.ndarray


class NGramTable:
    """Counts of every n-gram in the training split, up to `order`.

    Scoring interpolates between orders rather than smoothing each one. A
    trigram history is usually unseen, and add-k over V**3 cells would put
    most of the mass on histories that never occurred; mixing with the order
    below sends an unseen trigram to its bigram, and then to its unigram.
    Only the unigram is smoothed, because nothing sits below it to catch a
    zero.

    Every order is stored the same way — sorted keys with a parallel array of
    counts, looked up by binary search. Order 1's keys are just the token ids.
    """

    order: int
    lam: float
    k: float
    vocab_size: int
    tables: dict[int, Counts]

    def __init__(
        self, order: int, vocab_size: int, lam: float = 0.5, k: float = 0.1
    ) -> None:
        cap = max_order_for(vocab_size)
        if not 1 <= order <= cap:
            raise ValueError(
                f"order must be 1..{cap} at vocab_size {vocab_size}, got {order}"
            )
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f"lam must be in [0, 1], got {lam}")
        self.order = order
        self.lam = lam
        self.k = k
        self.vocab_size = vocab_size
        self.tables = {}

    def _pack(self, *columns: np.ndarray) -> np.ndarray:
        """Fold n token columns into one integer key per position, by reading
        each n-gram as a base-V numeral — so comparing keys compares n-grams
        in reading order, and one key stands in for the whole tuple."""
        return np.ravel_multi_index(columns, dims=(self.vocab_size,) * len(columns))

    def _ngram_keys(self, tokens: np.ndarray, n: int) -> np.ndarray:
        """Every n-gram in `tokens`, packed, indexed by where it starts."""
        span = len(tokens) - n + 1
        return self._pack(*[tokens[i : span + i] for i in range(n)])

    def fit(self, tokens: np.ndarray) -> Self:
        tokens = np.asarray(tokens)
        for n in range(1, self.order + 1):
            # np.unique sorts, which is what lets _count binary-search.
            keys, counts = np.unique(self._ngram_keys(tokens, n), return_counts=True)
            self.tables[n] = Counts(keys, counts.astype(np.float64))
        return self

    def _count(self, n: int, keys: np.ndarray) -> np.ndarray:
        """How many times each of `keys` was seen, 0 where it never was."""
        table = self.tables[n]
        # searchsorted gives the slot a key would occupy, not whether it sits
        # there. A seen key lands on itself; an unseen one lands on its
        # neighbour, so the equality test is what turns position into a hit.
        slot = np.searchsorted(table.keys, keys).clip(max=len(table.keys) - 1)
        return np.where(table.keys[slot] == keys, table.counts[slot], 0.0)

    def logprob(self, tokens: np.ndarray) -> np.ndarray:
        """log p(w_t | history), one value per scored position.

        Scoring starts at `order - 1`, so every order covers the same
        positions and the interpolation below is well defined.
        """
        tokens = np.asarray(tokens)
        start = self.order - 1
        end = len(tokens)
        if end <= start:
            raise ValueError(f"need more than {start} tokens, got {end}")
        targets = tokens[start:]

        # The bottom of the chain, and the only level needing smoothing.
        total = self.tables[1].counts.sum()
        p = (self._count(1, targets) + self.k) / (total + self.k * self.vocab_size)

        for n in range(2, self.order + 1):
            # The n-grams ending at the scored positions, so each one's final
            # token is that position's target. A history is the same key with
            # that final base-V digit divided off, so the two cannot drift.
            full = self._ngram_keys(tokens, n)[start - n + 1 :]
            history = full // self.vocab_size
            numerator = self._count(n, full)
            denominator = self._count(n - 1, history)
            # An unseen history has no maximum-likelihood estimate; the lower
            # order then carries the prediction alone.
            seen = denominator > 0
            p_ml = np.divide(
                numerator, denominator, out=np.zeros(len(full)), where=seen
            )
            p = self.lam * p_ml + (1.0 - self.lam) * p

        return np.log(p)

    def cross_entropy(self, tokens: np.ndarray) -> float:
        """Mean negative log-probability, in nats per token."""
        return float(-self.logprob(tokens).mean())


# The interpolation weight is the one hyperparameter that matters, and the
# right value falls as order rises: a bigram context is almost always seen
# and wants no backoff, a 4-gram context usually is not.
LAMBDA_CANDIDATES = (0.5, 0.7, 0.85, 0.95, 0.99, 0.999)


def tune_lambda(
    order: int, train: np.ndarray, holdout_frac: float, k: float, vocab_size: int
) -> float:
    """The interpolation weight that scores best on a held-out slice of *train*.

    Tuning on val would be choosing the baseline's number after seeing the
    answer, so the last `holdout_frac` of train is held back and val is not
    touched until the final score.
    """
    cut = int(len(train) * (1.0 - holdout_frac))
    table = NGramTable(order, k=k, vocab_size=vocab_size).fit(train[:cut])
    holdout = train[cut:]

    def score(lam: float) -> float:
        table.lam = lam
        return table.cross_entropy(holdout)

    return min(LAMBDA_CANDIDATES, key=score)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score an n-gram table on TinyStories."
    )
    parser.add_argument(
        "--order",
        type=int,
        default=3,
        help="n-gram order (capped by the vocabulary size)",
    )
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
        "--sweep", action="store_true", help="score every order from 1 to --order"
    )
    parser.add_argument(
        "--compare",
        type=float,
        default=None,
        help="a transformer val/loss (nats per token) to print alongside, if given",
    )
    args = parser.parse_args()

    vocab_size = vocab_size_from_bins()
    train = load_tokens("train")
    scored = load_tokens(args.split)
    if args.max_tokens:
        scored = scored[: args.max_tokens]

    orders = range(1, args.order + 1) if args.sweep else [args.order]
    print(
        f"fit on train ({len(train):,} tokens), scored on {args.split} ({len(scored):,} tokens)"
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
        print(f"{order:>5}  {lam:>6.3f}  {ce:>13.4f}  {np.exp(ce):>10.1f}")

    # Only print a comparison when one is handed in, so the script never asserts
    # a figure from some earlier run as if it were this one's.
    if args.compare is not None:
        print(
            f"\nfor comparison, the transformer reached val/loss "
            f"{args.compare:.4f} (perplexity {np.exp(args.compare):.1f})"
        )


if __name__ == "__main__":
    main()
