# Simplifying the toy trainer

Date: 2026-12-22
Status: design, pending approval
Supersedes parts of: `docs/specs/2026-12-20-tinystories-toy-trainer-design.md`

## Intent

`train.py` is post content. The implementation post inlines it with
`{% include_source %}`, and the earlier spec's anti-goal is explicit: *"A script
too long to read. If `train.py` grows past what belongs in a blog post, the post
has lost its point."*

Since then it accumulated an eight-flag `argparse` surface, a cache-validity
check against `meta.json`, and timestamped per-run TensorBoard directories. Each
was justified on its own — the cache check exists so a changed `--max-stories`
cannot pair new ids with an old vocabulary — but together they turn a reading
artifact into a tool. This strips it back to a script whose constants are at the
top and whose body is the training loop.

## Why now

The frozen 512-word vocabulary (`MAX_STORIES`) means there is no longer a
`--max-stories` to invalidate the cache against, so the *reason* the cache check
existed is gone. What remains is "the bins are here or they are not."

## Goals

- `train.py` fits on a page: one constants block, then the loop.
- One command reproduces the run, with no flags.
- Running it twice is still cheap — the bins are reused, not rebuilt.

## Non-goals

- Changing the model, the tokenizer, the training math, or the logged numbers.
  The payoff run's results must stay reproducible.
- Changing how `ngram.py` gets its bins.

## Anti-goals

- **A silent stale-bins bug.** The cache check must never pair a vocabulary with
  bins tokenized against a different one.
- **Reintroducing flags one at a time.** If a knob needs tuning later, it is a
  constant edit, not a new flag.

## Approaches

**Drop caching entirely.** Shortest script, and the honest shape for a toy. But
it re-tokenizes on every start: measured 9.5 s for 20k stories, so ~1.5–2 min
for the full 200k — roughly 20% overhead on the 487 s payoff run, paid on every
invocation. Rejected as the default; kept in mind as the fallback if the cache
branch ever grows past five lines.

**Drop only `argparse`.** Least change, but the `meta.json` comparison would
survive with nothing left to compare, so the script keeps machinery that no
longer has a purpose.

**Chosen: constants at the top, a five-line cache check, one TensorBoard
directory.** With `MAX_STORIES` frozen, the cache check reduces to "do the three
files exist" — no `meta.json`, no `--rebuild`, no flag that could invalidate it.
`make_figures.py` then has exactly one directory to read.

## Design

### `train.py`

A constants block at the top replaces every flag:

```python
# --- the corpus ------------------------------------------------------------
MAX_STORIES = 200_000
VOCAB_SIZE = 512

# --- the run ---------------------------------------------------------------
STEPS = 10_000
BATCH_SIZE = 64
LR = 3e-3
SAMPLE_EVERY = 2_000
SEED = 123

# --- the model -------------------------------------------------------------
CTX_LEN = 128
EMB_DIM = 8
N_HEADS = 2
N_LAYERS = 4
DROP_RATE = 0.1
PROMPT = "Once upon a time"
```

The existing module constants (`WARMUP_STEPS`, `LOG_EVERY`, `PRINT_EVERY`) stay
where they are; they were never flags. `DEVICE`, the two path roots and
`DATA_DIR` keep their current definitions.

`prepare()` keeps its signature minus the arguments and loses `meta.json`:

```python
def prepare() -> WordTokenizer:
    """The tokenized bins, building them from TinyStories if they are absent."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cached = (DATA_DIR / "vocab.json", DATA_DIR / "train.bin", DATA_DIR / "val.bin")
    if all(path.exists() for path in cached):
        print(f"Using cached bins in {DATA_DIR}")
        return WordTokenizer.load(DATA_DIR / "vocab.json")
    # ... unchanged: load both splits, build the vocab from train only,
    # encode, tofile, save vocab.json. Returns the tokenizer.
```

Deleted: `parse_args`, `meta.json` and its read/write, the `max_stories` and
`rebuild` parameters, and the `--prepare-only` early exit. `train()` loses its
`args` parameter and reads the constants; `build_model(vocab_size)` reads the
model constants. The `__main__` block becomes:

```python
if __name__ == "__main__":
    prepare()
    train()
```

The `SummaryWriter` target collapses from
`OUTPUT_DIR / "tensorboard" / f"run-{time.strftime(...)}"` to
`OUTPUT_DIR / "tensorboard"`.

**The stale-bins hazard this reintroduces, and why it is acceptable.** The
cache is keyed on nothing but presence, so editing `MAX_STORIES` and re-running
would read bins tokenized against the old vocabulary. The mitigation is that
changing `MAX_STORIES` now means deleting `input/TinyStories/` by hand — a
deliberate act, not a flag. This goes in the constants comment, so a reader
editing that line is told.

### `make_figures.py`

`resolve_run` and its `run` positional argument are deleted; the
`EventAccumulator` points at `TB = OUTPUT_DIR / "tensorboard"` directly, and the
`argparse` block goes with it. The load, style and render code is untouched.

Deleting `resolve_run` also drops its "newest by directory name, not mtime"
comment, which no longer describes anything.

### `REPORT.md`

Its "Reproducing the figure" section documents the old no-flag-free world:
`make_figures.py run-20261221-152830`, and the claim that a directory is exactly
one run. Both stop being true. The run command in "The run" also loses its
flags. Prose edits only; the recorded numbers stand.

## Consequences

- History stays reachable: `run-20261221-152830/` is gitignored, so collapsing
  the path does not orphan a tracked artifact — but every run after this appends
  another event file to the same stream, and two runs in one `tensorboard/`
  produce repeating, non-monotonic steps. `make_figures.py` therefore refuses to
  plot a directory holding more than one run's events.
- `output/figures/loss.png` is unchanged: it is already generated from that one
  run's events.
- `ngram.py` is unaffected. It reads `train.bin` / `val.bin`, and the five-line
  cache branch still writes them when absent.

## Left to the builder

- Whether the constants block is one block or two, and how much of the comment
  on `MAX_STORIES` survives into the post.
- Whether `REPORT.md`'s reproduce section becomes a bare command or keeps its
  explanation.
