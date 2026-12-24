# ngram_simple.py Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py` — the same n-gram model as `ngram.py`, written so the model is the only thing on the page.

**Architecture:** One new module. Counts are a `dict[int, Counter]` keyed by tuples of token ids, replacing `ngram.py`'s packed base-V integer keys and `searchsorted` lookups. Scoring is a per-position loop that looks up every denominator directly instead of reusing the order below's numerators shifted along. No numpy: the file is `Counter`, a plain fold, and `math.log`.

**Tech Stack:** Python 3.11, stdlib only (`argparse`, `json`, `math`, `collections.Counter`), ruff 0.16. `train.py` supplies `DATA_DIR` and `load_tokens`.

**Spec:** `docs/specs/2026-12-24-ngram-simple-design.md`

## Global Constraints

- Python 3.11 and the project venv. Commands run as `femtochat/.venv/bin/python <path>`.
- **No tests.** Per `CLAUDE.md`, verification is running the real command. Every task below verifies by running the thing.
- `ngram.py`, `train.py`, `tokenizer.py`, `model.py`, `sample.py`, `sweep.py` and `make_figures.py` are **not modified**.
- Paths arrive from `from train import DATA_DIR, load_tokens` — no `Path.cwd()`, no bare relative path, no local `SCRIPT_DIR`.
- `FEMTOCHAT_INPUT_DIR` must keep working: it reaches `ngram_simple.py` only through `train.py`'s resolution, which is untouched.
- The model, verbatim: unigram add-k `(c(w) + k) / (N + k * V)`; for `n = 2..order` an unseen history contributes `p_ml = 0.0` and `p` still becomes `lam * 0.0 + (1 - lam) * p`.
- Defaults, copied from `ngram.py`: `k = 0.1`, `lam = 0.5`, `--order 3`, `--holdout 0.1`, `--split val`, `LAMBDA_CANDIDATES = (0.5, 0.7, 0.85, 0.95, 0.99, 0.999)`.
- `ruff check` and `ruff format --check` must pass from the repo root and from the post folder.
- `output/figures/*.png`, `REPORT.md` and the executed plans are not touched.

## Review Focus

Failure modes the spec implies but no task's tests exercise. Each gets a verification step in the task that owns the code.

1. **An unseen history at order n.** `ngram.py:133`'s comment says the lower order "carries the prediction alone", but line 138 multiplies `p` by `(1 - lam)` first. A version written from the comment disagrees with the recorded numbers. Task 1's agreement check is what catches it.
2. **`--order 1`.** There is nothing below the unigram to interpolate with, so the tuned `lam` is meaningless — `ngram.py` prints `1.000` for that row so the column reads sensibly. Task 2 checks the first sweep row.
3. **A scored token whose unigram count is 0.** Add-k is the only thing between it and `log(0)`. Task 1 scores a slice containing an id absent from the fitted stream.
4. **`FEMTOCHAT_INPUT_DIR`.** A wrong corpus root produces a plausible-looking table. Task 2 compares the resolved `DATA_DIR` rather than a score.
5. **A scored stream shorter than the order.** The position loop would be empty and the mean of nothing is a `nan`. `ngram.py:108` raises a `ValueError` instead. Task 1 pins the same refusal.

---

### Task 1: The table

**Files:**
- Create: `femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py`

**Interfaces:**
- Consumes: `DATA_DIR`, `load_tokens` from `train.py` — already exported, unchanged.
- Produces: `NGramTable` with attributes `order`, `lam`, `k`, `vocab_size`, `counts`; methods `fit(tokens) -> Self`, `logprob(tokens) -> list[float]`, `cross_entropy(tokens) -> float`.

- [ ] **Step 1: Write the table**

Module docstring one line: `"""An n-gram count table written to be read: plain counters over tuple keys."""`

Imports, in this order: `argparse`, `json`, `math`, `from collections import Counter`, `from typing import Self`, then the local block `from train import DATA_DIR, load_tokens`.

```python
LAMBDA_CANDIDATES = (0.5, 0.7, 0.85, 0.95, 0.99, 0.999)


class NGramTable:
    """Interpolated n-gram probabilities over a fitted count table."""

    order: int
    lam: float
    k: float
    vocab_size: int
    counts: dict[int, Counter]

    def __init__(self, order: int, vocab_size: int, lam: float = 0.5, k: float = 0.1) -> None:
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
        tokens = tokens.tolist()
        self.counts = {
            n: Counter(zip(*(tokens[i:] for i in range(n))))
            for n in range(1, self.order + 1)
        }
        return self
```

`fit`'s only comment, because a reader would otherwise assume it wrong: the `.tolist()` is what keeps every key below a tuple of plain `int`, since `np.uint16` hashes equal to an int but boxes slowly and mixing the two in one dict is a trap. The `zip(*(tokens[i:] ...))` line gets a one-line comment naming what it builds.

Both guards mirror `ngram.py:57-62`, minus the order ceiling `max_order_for` exists to impose. The unigram-coverage assertion has no counterpart here: it exists in `ngram.py` only because a packed key is read back by binary search and a missing id would land on its neighbour's count, and a dict lookup that misses returns nothing — which is precisely the case add-k is written for.

- [ ] **Step 2: Write `logprob` and `cross_entropy`**

The loop shape is the design's decision, so it is pinned:

```python
def logprob(self, tokens) -> list[float]:
    """log p(w_t | history), one value per position past the first full window."""
    tokens = tokens.tolist()
    if len(tokens) < self.order:
        raise ValueError(f"need at least {self.order} tokens, got {len(tokens)}")

    total = self.counts[1].total()
    denominator_total = total + self.k * self.vocab_size
    out = []
    for i in range(self.order - 1, len(tokens)):
        target = (tokens[i],)
        p = (self.counts[1][target] + self.k) / denominator_total
        for n in range(2, self.order + 1):
            history = tuple(tokens[i - n + 1 : i])
            seen = self.counts[n - 1][history]
            # An unseen history has no maximum-likelihood estimate, so it
            # contributes nothing — but the lower order still loses weight.
            p_ml = self.counts[n][history + target] / seen if seen else 0.0
            p = self.lam * p_ml + (1.0 - self.lam) * p
        out.append(math.log(p))
    return out


def cross_entropy(self, tokens) -> float:
    """Mean negative log-probability, in nats per token."""
    scores = self.logprob(tokens)
    return -sum(scores) / len(scores)
```

The comment on `p_ml` is load-bearing and is Review Focus 1. `ngram.py:133`'s comment says the lower order carries the prediction alone; its code does not — line 138 multiplies by `(1 - lam)` even when the estimate is 0. This file follows the code, because the code is what produced `2.3416`.

- [ ] **Step 3: ruff**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
R=$PWD/femtochat/.venv/bin/ruff
(cd femtochat/2026-12-06-implementation-of-femtochat && $R check ngram_simple.py && $R format ngram_simple.py)
```

Expected: `All checks passed!`. Then re-read the file — `format` may have rewrapped the `__init__` signature and the slice in `history`.

- [ ] **Step 4: Agree with `ngram.py` on a small slice**

The check that the readable file implements the same model. A scratch driver, outside the repo, because this file has no CLI yet.

```bash
mkdir -p /tmp/ngram-simple
cat > /tmp/ngram-simple/agree.py <<'PY'
import sys
sys.path.insert(0, "femtochat/2026-12-06-implementation-of-femtochat")
import ngram
import ngram_simple

V = ngram.vocab_size_from_bins()
train = ngram.load_tokens("train")[:2_000_000]
val = ngram.load_tokens("val")[:40_000]

for order in (1, 2, 3, 4):
    for lam in (0.5, 0.7, 0.95):
        fast = ngram.NGramTable(order, vocab_size=V, lam=lam).fit(train)
        slow = ngram_simple.NGramTable(order, vocab_size=V, lam=lam).fit(train)
        a, b = fast.cross_entropy(val), slow.cross_entropy(val)
        print(f"order {order} lam {lam}: ngram {a:.6f}  simple {b:.6f}  diff {abs(a-b):.2e}")
        assert abs(a - b) < 1e-6, (order, lam, a, b)
print("agree")
PY
femtochat/.venv/bin/python /tmp/ngram-simple/agree.py
```

Expected: twelve lines, every `diff` about `1e-14`, then `agree`. The only difference between the two is that numpy sums the logs pairwise and this file folds them left to right.

A `diff` near `1e-2` means the arithmetic diverged — most likely Review Focus 1. Do not relax the tolerance; find the difference.

- [ ] **Step 5: Pin the empty and the unigram-zero cases**

Review Focus 3 and 5. Written inline here, not in a file, since neither is a lasting artifact.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python - <<'PY'
import sys, math
sys.path.insert(0, "femtochat/2026-12-06-implementation-of-femtochat")
import ngram, ngram_simple

V = ngram.vocab_size_from_bins()
train = ngram.load_tokens("train")[:100_000]
table = ngram_simple.NGramTable(order=3, vocab_size=V, lam=0.5).fit(train)

# Review Focus 3: a target the fitted stream never contained. Add-k is the
# only thing between it and log(0), so a negative unigram count would show up
# here as an inf or a ValueError from math.log rather than a number.
seen = {token for token in train.tolist()}
absent = next(i for i in range(V) if i not in seen)
print("absent token", absent, "->", table.logprob([1, 2, absent, 4]))

# Review Focus 5: fewer tokens than the order.
try:
    table.logprob([7, 8])
except ValueError as exc:
    print("refused:", exc)
else:
    raise SystemExit("expected a ValueError for a stream shorter than the order")
PY
```

Expected: `absent token <id> -> [<a>, <b>]` — a two-element list of finite negative floats, since order 3 scores only the positions with a full window — then `refused: need at least 3 tokens, got 2`. A `ValueError` from `math.log`, or an `inf`, means the add-k term is not reaching the unigram.

- [ ] **Step 6: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py
git commit -m "Add an n-gram table keyed on tuples rather than packed integers

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: The CLI

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py` (append)

**Interfaces:**
- Consumes: `NGramTable`, `LAMBDA_CANDIDATES` from Task 1.
- Produces: `tune_lambda(order, train, holdout_frac, k, vocab_size) -> float`, `main() -> None`. Nothing later depends on either.

- [ ] **Step 1: Write `tune_lambda`**

```python
def tune_lambda(order: int, train, holdout_frac: float, k: float, vocab_size: int) -> float:
    """The interpolation weight that scores best on a held-out slice of *train*."""
    cut = int(len(train) * (1.0 - holdout_frac))
    table = NGramTable(order, k=k, vocab_size=vocab_size).fit(train[:cut])
    holdout = train[cut:]

    def score(lam: float) -> float:
        table.lam = lam
        return table.cross_entropy(holdout)

    return min(LAMBDA_CANDIDATES, key=score)
```

Same as `ngram.py:150` in every line that matters; the signature order (`order, train, holdout_frac, k, vocab_size`) is copied verbatim so the two read side by side.

- [ ] **Step 2: Write `main()` and the guard**

Parser built inside `main()`, `description="Score a readable n-gram table on TinyStories."`, and the guard is exactly two lines.

Flags, with these defaults: `--order` (3), `--lam` (`None`), `--holdout` (0.1), `--k` (0.1), `--split` ("val"), `--max-tokens` (`None`), `--fit-tokens` (`None`, meaning the whole split), `--sweep` (store_true).

Then:

```python
vocab = json.loads((DATA_DIR / "vocab.json").read_text())["vocab"]
vocab_size = len(vocab)
train = load_tokens("train")
if args.fit_tokens:
    train = train[: args.fit_tokens]
scored = load_tokens(args.split)
if args.max_tokens:
    scored = scored[: args.max_tokens]
```

The `vocab_size` lines carry one comment: `V` is the vocabulary's size, not the number of distinct tokens the stream happened to contain, and it is what add-k divides by.

A header in `ngram.py`'s shape, opening with the resolved bins directory — that is what makes a capped `--fit-tokens` run and a wrong corpus root both visible at a glance rather than inferable from a plausible number:

```
bins {DATA_DIR}
fitted on train ({n} tokens), scored on {split} ({n} tokens)
vocabulary size {V}, k={k}

{'order':>5}  {'lam':>6}  {'cross-entropy':>13}  {'perplexity':>10}
```

The per-order loop, mirroring `ngram.py:220-229`:

```python
orders = range(1, args.order + 1) if args.sweep else [args.order]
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
```

The `order == 1` branch is Review Focus 2.

- [ ] **Step 3: ruff, from both directories**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
R=$PWD/femtochat/.venv/bin/ruff
(cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon && $R check femtochat/2026-12-06-implementation-of-femtochat/ && $R format --check femtochat/2026-12-06-implementation-of-femtochat/)
(cd femtochat/2026-12-06-implementation-of-femtochat && $R check . && $R format --check .)
```

Expected: `All checks passed!` and `8 files already formatted` from both. `ngram_simple.py` must not appear in a rewrite list.

- [ ] **Step 4: Agree with `ngram.py` through the CLI, on the full split**

The real check. Same flags, same fit stream, both fit the whole train split.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
P=femtochat/2026-12-06-implementation-of-femtochat
for order in 2 3 4; do
  for lam in 0.700 0.950; do
    printf 'order %s lam %s\n' $order $lam
    femtochat/.venv/bin/python $P/ngram.py        --order $order --lam $lam --max-tokens 40000 | tail -1
    femtochat/.venv/bin/python $P/ngram_simple.py --order $order --lam $lam --max-tokens 40000 | tail -1
  done
done
```

Expected: for each pair the two rows are identical in all four columns. Both files fit all 42,810,972 train tokens, so this takes a couple of minutes per pair.

The recorded values for the same runs, from `/tmp/femtochat-coherence/baseline/ngram.txt` in `docs/plans/2026-12-24-coherent-toy-trainer.md`: order 2 at `lam 0.999` is `3.2204`, order 3 at `0.950` is `2.5822`, order 4 at `0.700` is `2.3416`. They are **not** the expectation here — the expectation is that the two files agree with each other. If one of them drifts from the recorded value, say so and stop rather than editing either file.

- [ ] **Step 5: Sweep, and time it**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
time femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py \
  --order 4 --sweep --max-tokens 40000
```

Expected: four rows, the first with `lam` printed as `1.000` and the last cross-entropy near `2.3416`, and a falling column. Record the wall-clock time in the task's notes: the spec accepts "minutes, not seconds" for this, and this is where that is either true or not.

Then the same sweep capped, which is the form to use while iterating:

```bash
time femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py \
  --order 4 --sweep --fit-tokens 2000000 --max-tokens 40000
```

Expected: seconds, and a table that is *not* expected to match the fast file's — a different fitted stream is a different model.

- [ ] **Step 6: Check the env var still reaches the bins**

Review Focus 4. Compares the resolved path, not a score.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
FEMTOCHAT_INPUT_DIR=$PWD/femtochat/input/v4000 femtochat/.venv/bin/python -c "
import sys; sys.path.insert(0, 'femtochat/2026-12-06-implementation-of-femtochat')
import ngram_simple; print('DATA_DIR =', ngram_simple.DATA_DIR)
"
```

Expected: `.../femtochat/input/v4000/TinyStories`. Rerun with the variable unset and expect `.../femtochat/input/TinyStories`. If `v4000` does not exist locally, use whichever sibling under `femtochat/input/` does.

- [ ] **Step 7: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py
git commit -m "Give the readable n-gram table a CLI and a tuned interpolation weight

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: Whole-folder pass

The per-task checks each proved one file in isolation. This one proves the folder agrees with itself.

**Files:**
- Modify: none. This task only verifies, and fixes if something is wrong.

**Interfaces:**
- Consumes: every earlier task.

- [ ] **Step 1: Run it from both directories**

The path-resolution invariant.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py \
  --order 2 --fit-tokens 2000000 --max-tokens 20000
cd femtochat/2026-12-06-implementation-of-femtochat
../../femtochat/.venv/bin/python ngram_simple.py --order 2 --fit-tokens 2000000 --max-tokens 20000
```

Expected: the same two rows and the same printed paths in both runs. A difference means a path resolved from the cwd.

- [ ] **Step 2: Run every entry point in the folder**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon/femtochat/2026-12-06-implementation-of-femtochat
for f in tokenizer.py model.py sample.py; do printf '%-18s ' $f; ../../femtochat/.venv/bin/python $f >/dev/null && echo OK || echo FAIL; done
../../femtochat/.venv/bin/python ngram.py --order 2 --max-tokens 20000
../../femtochat/.venv/bin/python ngram_simple.py --help
```

Expected: three `OK`s, `ngram.py`'s own two-row table untouched, and `--help` printing the one-line description.

- [ ] **Step 3: Confirm nothing outside the new file moved**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
git status --short
git diff --stat HEAD~2 -- . ':!femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py' ':!docs'
```

Expected: `git status` shows only the two commits' files; the `diff --stat` is empty. `output/figures/` and `REPORT.md` must be clean.

- [ ] **Step 4: Report rather than fix**

If any check above fails, report which one, with its output, rather than adjusting the check to pass. Task 1's agreement check is the one that says the readable file teaches the right model; a check edited to go green is worse than one that fails.

---

## Notes for the reviewer

- The two files are meant to be read side by side. Any divergence in a name, a default or a signature order that has no reason is a finding, since the post's whole value is that they are the same model twice.
- The exception is `--fit-tokens`, which `ngram.py` has no counterpart for. It exists because Python dicts cost a few GiB and a couple of minutes at 42.8M tokens, and it defaults to the full split so `--sweep` stays comparable.
- Task 2's Step 5 asks for a measured wall-clock. The spec's consequence section claims "minutes, not seconds" for a sweep; that number either confirms it or replaces it.
