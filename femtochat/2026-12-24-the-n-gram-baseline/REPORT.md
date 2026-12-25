# femtochat: the n-gram baseline on TinyStories

The post's external comparator: an n-gram count table scored on TinyStories, at
both vocabularies the transformer ablation uses. This file records the numbers
the post's table quotes, and the commands behind them — they otherwise existed
only in the terminal transcript of the run that produced them.

## The commands

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input" femtochat/.venv/bin/python \
  femtochat/2026-12-24-the-n-gram-baseline/ngram.py --order 4 --sweep --max-tokens 40000
```

The V=4000 row set is the same command against the other bins:

```bash
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v4000" femtochat/.venv/bin/python \
  femtochat/2026-12-24-the-n-gram-baseline/ngram.py --order 4 --sweep --max-tokens 40000
```

Both fit on the full train split, 42,810,972 tokens, and score the first 40,000
validation tokens. `--max-tokens` bounds the scored stream only; the fit is the
whole split, so the two tables are comparable to each other. `--lam` is tuned
per order on a 10% holdout slice of *train*, never on val.

The override is absolute on purpose. `ngram.py` puts the environment value
straight into `Path(...)` with no resolution, exactly as `train.py` does, so a
relative value would resolve against the caller's working directory rather than
the script's.

## V=1000 — `femtochat/input/tinystories-dataset`

| order | lam | cross-entropy | perplexity |
|---|---|---|---|
| 1 | 1.000 | 5.0869 | 161.9 |
| 2 | 0.999 | 3.2204 | 25.0 |
| 3 | 0.950 | 2.5822 | 13.2 |
| 4 | 0.700 | 2.3416 | 10.4 |

## V=4000 — `femtochat/input/v4000/tinystories-dataset`

| order | lam | cross-entropy | perplexity |
|---|---|---|---|
| 1 | 1.000 | 5.5626 | 260.5 |
| 2 | 0.990 | 3.5213 | 33.8 |
| 3 | 0.850 | 2.8457 | 17.2 |
| 4 | 0.700 | 2.6381 | 14.0 |

## Which file produced these

`femtochat/2026-12-24-the-n-gram-baseline/ngram.py` — the readable table the post
inlines.

The packed implementation that produced the V=1000 row set first,
`femtochat/2026-12-06-implementation-of-femtochat/ngram.py`, moved to
`femtochat/_archive/scripts/ngram.py` on 2026-12-24. It is byte-identical there
and no longer runs in place, because it imported `DATA_DIR` and `load_tokens`
from a `train.py` that no longer sits beside it. It is kept as the provenance of
these numbers; the readable file is the reproduction path.

The two agreed exactly on the same command when checked on 2026-12-24 at
V=1000: all four cross-entropies to four decimals, and the same tuned `lam`
values — 1.000, 0.999, 0.950, 0.700. Each tuned independently on its own
held-out slice, so what agrees is the model, not merely the arithmetic.

## What is not recorded here

The transformer's losses. They are in
`femtochat/2026-12-27-implementation-of-femtochat/REPORT.md`, which is the run
record for the vocabulary and capacity ablation.
