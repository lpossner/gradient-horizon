"""An n-gram count table written to be read: plain counters over tuple keys."""

import math
from collections import Counter
from typing import Self

LAMBDA_CANDIDATES = (0.5, 0.7, 0.85, 0.95, 0.99, 0.999)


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
