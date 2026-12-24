# An n-gram table written to be read

Date: 2026-12-24
Status: draft, awaiting approval
Relates to: `docs/specs/2026-12-24-coherent-toy-trainer-design.md`

## Intent

`femtochat/2026-12-06-implementation-of-femtochat/ngram.py` computes the right
numbers and is hard to read, because three of its structures exist to buy speed
rather than to express the model: an n-gram is packed into a base-V integer
(`ravel_multi_index`), the counts live in sorted arrays read back by
`searchsorted`, and the interpolation loop's denominator reuses the order below's
numerator shifted along so only the first is looked up. The implementation post
is meant to inline these files, so a reader meets that file as prose.

This adds a second n-gram file beside it, written so the model is the only thing
on the page. It is a post artifact in the sense `docs/roadmap.md:394` already
sanctions for `model.py` — written to be read, not the thing that produces the
recorded numbers.

## Goals

- Every line of the model is a line of the model: a tuple of token ids is the
  key, a `Counter` is the count, a `dict` lookup is a lookup.
- The same model as `ngram.py` — same interpolation, same add-k, same tuned
  `lam` candidates — so the two can be run side by side and agree.
- Runnable and self-sufficient: `--sweep` prints a table in the same shape as
  `ngram.py`'s, from the same bins.

## Non-goals

- Replacing, modifying or renaming `ngram.py`. It keeps producing the cross-
  entropies the ablation plan and `REPORT.md` record.
- Writing the post, or adding an include to it. The author writes the prose.
- Matching `ngram.py`'s CLI surface. No `--compare`, no `--split`.
- Editing the executed plans that count seven scripts in this folder.

## Anti-goals

- **A file that quietly computes a different model.** If the readable version
  can't be checked against `ngram.py`, it teaches something false.
- **Reintroducing the packing to buy speed.** Speed is not this file's job; the
  fast one already exists.

## Constraints

- Python 3.11, project venv. `ruff check` and `ruff format --check` must pass
  from the repo root and from the post folder — the folder's existing invariant,
  which now covers 8 files instead of 7.
- `python femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py` must
  work from any directory; paths resolve from `Path(__file__).resolve().parent`
  or arrive from an import.
- No new dependency.

## Approaches

**A — Illustration.** Fit + score + a small `main()` and `tune_lambda`, ~110
lines, no CLI beyond `--order --lam --k --holdout --split --max-tokens
--fit-tokens --sweep`.

**B — Drop-in sibling.** Same CLI surface as `ngram.py`, ~150 lines, so either
file reproduces the same row. Rejected: the extra lines are argument parsing and
tuning scaffolding, and a post-inlined file can least afford those.

**Chosen: A.**

## Design

### The model, stated once

For the unigram, add-k smoothing, the only level that has it:

$$p_1(w) = \frac{c(w) + k}{N + kV}$$

For $n = 2 \ldots \text{order}$, interpolate the maximum-likelihood estimate with
the order below:

$$p_n(w \mid h) = \lambda \frac{c(hw)}{c(h)} + (1 - \lambda)\, p_{n-1}(w \mid h')$$

When the history was never seen the ratio is undefined and is taken as zero, so
the lower order carries the prediction — but $p$ is **still** weighted by
$(1 - \lambda)$. Reading `ngram.py:133`'s comment ("the lower order carries the
prediction alone") as licence to leave $p$ unscaled is a different model: it
differs from the recorded numbers by up to 1.88 nats at order 4 and would not
reproduce `2.3416`. The code follows `ngram.py:138`, which is what produced the
numbers; the comment there is what is inaccurate.

$\lambda = 1$ at any order above 1 is refused rather than evaluated: with no
backoff an unseen history has probability exactly zero and its logarithm is
undefined. `ngram.py` accepts it and returns an `inf` table; refusing beats
crashing on `math domain error`.

`logprob` returns $\log p$ at each position from `order - 1` onward;
`cross_entropy` is the mean of its negation.

### Structure

`NGramTable` mirrors `ngram.py`'s attribute block — `order`, `lam`, `k`,
`vocab_size` — so the two files read as the same model twice. The counts are
where they diverge: a plain `dict[int, Counter]`, `counts[n][(w1, ..., wn)]`,
indexed by tuples of token ids.

Two of `ngram.py`'s guards then disappear, and that is the point:

- `max_order_for` (`ngram.py:22`) caps `--order` by numpy's intp ceiling. A tuple
  key has no ceiling.
- The `fit` assertion that the unigram table covers every id
  (`ngram.py:86-92`) exists because a packed key is read back by binary search
  and a missing id would land on its neighbour's count. A dict lookup that misses
  returns nothing, and add-k is exactly the case for a word with count 0.

The scoring core:

```python
for i in range(order - 1, len(tokens)):
    p = (counts[1][(tokens[i],)] + k) / (total + k * vocab_size)
    for n in range(2, order + 1):
        history = tuple(tokens[i - n + 1: i])
        seen = counts[n - 1][history]
        p_ml = counts[n][history + (tokens[i],)] / seen if seen else 0.0
        p = lam * p_ml + (1 - lam) * p
    out.append(log(p))
```

### The one idiom

Counts are built as `Counter(zip(*(tokens[i:] for i in range(n))))`. The obvious
alternative — `Counter(tuple(tokens[i:i+n]) for i in range(...))` — is four times
slower on the full train split, and the split is real here, so the idiom stays,
with a comment saying what it does.

`fit` and `logprob` take `.tolist()` of the loaded memmap first, so every key
below is a tuple of plain `int`. Tuple keys of `np.uint16` hash equal to ints but
box slowly, and mixing the two in one dict is a trap.

### CLI

`--order` (default 3), `--lam` (tuned on a holdout when omitted), `--k` (0.1),
`--holdout` (0.1), `--split` (val), `--max-tokens` (cap the scored stream),
`--fit-tokens` (cap the fitted stream, default: the whole split), `--sweep`.

`--fit-tokens` is the one flag `ngram.py` has no counterpart for. Fitting in
Python costs gigabytes of dicts and a couple of minutes at 42.8M tokens; the cap
is the escape hatch, and the default is the full split so `--sweep` stays
comparable to `ngram.py`.

### Calls made here

- **Mirror `NGramTable` and keep `lam`/`k` spelled the same.** The post's value is
  reading the two side by side; different names would obscure that they are the
  same model. A `Counts` NamedTuple is *not* mirrored — its only job in
  `ngram.py` is to name two parallel arrays, and a dict needs no such name.
- **House comment style, not an annotated tutorial.** One-line module docstring,
  prose only where a reader would assume wrong. The teaching belongs in the
  post's prose; a file that explains itself twice is harder to read than one that
  doesn't explain itself once.
- `vocab_size` read from `vocab.json` in `main()` in two lines, rather than
  importing `vocab_size_from_bins` from `ngram.py` — it keeps the two files
  independent and shows where V comes from.

## Consequences

- **`--sweep` is minutes, not seconds.** Tuning scores six candidates over a 10%
  holdout per-position in Python. Accepted; `--holdout` controls it and the fast
  file is still there.
- **Memory.** Fitting order 4 over 42.8M tokens holds a few GiB of dicts and
  lists on top of the memmap. Fine on the M1 that runs this, and `--fit-tokens`
  exists for when it isn't.
- **A third n-gram file appears in the folder's story.** `ngram.py`, this, and
  the post's prose. The post is where the reader is told which is which.

## Verification

Nothing here is judged by reading the diff.

1. **Agreement with `ngram.py`.** Run both with the same `--order --lam --k
   --split --max-tokens`, fit both on the full train split, and require the
   printed cross-entropy to match to four decimals. This is the check that the
   readable file implements the same model rather than a plausible variant of it.
2. **`--sweep` reproduces the shape.** Orders 1–4, the same columns, and
   monotonically falling cross-entropy.
3. **`ruff check` and `ruff format --check`** from the repo root and from the
   post folder.
4. **Runs from both directories**, printing the same absolute path in its
   header.
5. **Nothing else moved.** `git status` shows only the new file and this doc.

## Left to the builder

The exact split of `fit` / `logprob` / `cross_entropy` / `tune_lambda` /
`main()`, the comment placement, and the header `main()` prints. All mechanical.
