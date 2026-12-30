# femtochat: the n-gram baseline on TinyStories

The post's external comparator: an n-gram count table scored on TinyStories, at
both vocabularies the transformer ablation uses. This file records the numbers
the post's table quotes, and the commands behind them — they otherwise existed
only in the terminal transcript of the run that produced them.

## The commands

```bash
cd ~/Projects/lpossner.github.io/gradient-horizon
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

## `--max-tokens 40000` does not compare to a transformer's validation loss

The two tables above are comparable to each other and to nothing else. A
transformer's `val/loss` is averaged over random windows drawn from the whole
4,534,219-token validation split, while these score its first 40,000 tokens —
and the opening of the split is measurably the easier part of it. Dropping
`--max-tokens` moves the V=1000 table by 0.24 nats:

| order | V=1000, 40k | V=1000, full split | V=4000, 40k | V=4000, full split |
|---|---|---|---|---|
| 1 | 5.0869 | 5.0931 | 5.5626 | 5.6488 |
| 2 | 3.2204 | 3.3623 | 3.5213 | 3.7298 |
| 3 | 2.5822 | 2.7911 | 2.8457 | 3.1230 |
| 4 | **2.3416** | **2.5819** | **2.6381** | **2.9731** |

Every comparison against a trained run belongs in the last column of its own
vocabulary, and the margins it produces are larger than the tables above imply:

| run | vocab | parameters | val/loss | margin |
|---|---|---|---|---|
| `baseline` | 1000 | 12,528 | 3.8075 | −1.226 |
| `params` | 1000 | 1,334,272 | 1.9338 | +0.648 |
| `scaling-v1000` | 1000 | 2,886,144 | 1.8594 | +0.723 |
| `scaling-530k` | 1000 | 5,817,600 | 1.7068 | +0.875 |
| `vocab` | 4000 | 36,528 | 4.1814 | −1.208 |
| `both` | 4000 | 1,718,272 | 2.0918 | +0.881 |

**The margin does not rank the runs the way the raw loss does, and it should
not be used across the two vocabularies.** `both` has the worst loss of the four
trained runs above and the second-best margin, because the V=4000 table it is
measured against sits 0.39 nats higher. That gap is not model quality: a
word-level V=1000 collapses 7.96% of tokens into `<unk>`, which is an easier
next-token problem with an identical token count. So nats/token is not
comparable across the two vocabularies here, and bits per byte does not rescue
it — the denominator genuinely does not move. The margin is a within-vocabulary
comparison and nothing more.

Both "full split" columns are fitted on the same 42,810,972 tokens, so they
compare vocabularies at fixed data. More data moves the table: the 620,000-story
corpus's train split is 132,335,666 tokens, and an uncapped fit on it reads
**2.5017** at order 4, V=1000. That fit, and the command behind it, are recorded
in `2027-01-03-scaling-and-training-the-first-iteration-of-femtochat/REPORT.md`.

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
`femtochat/2026-12-28-training-of-femtochat/REPORT.md`, which is the run
record for the vocabulary and capacity ablation.
