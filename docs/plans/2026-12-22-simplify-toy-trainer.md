# Simplify the Toy Trainer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Strip `train.py` back to a reading artifact — constants at the top, no flags, a five-line cache check — without changing the model, the training math, or the published loss curve.

**Architecture:** `train.py` replaces its eight `argparse` flags with module constants and drops `meta.json`, keeping only a "do the three files exist" reuse branch. Its TensorBoard target collapses from `tensorboard/run-<timestamp>/` to `tensorboard/`, so `make_figures.py` loses `resolve_run` and reads one directory. The payoff run's event file is migrated up into that directory so the committed `loss.png` regenerates byte-identical.

**Tech Stack:** Python 3.11, torch (MPS), numpy, `datasets` 4.5.0, TensorBoard, matplotlib. No new dependencies.

**Spec:** `docs/specs/2026-12-22-toy-trainer-simplification-design.md`

## Global Constraints

- Python 3.11 and the project venv. Commands run as `femtochat/.venv/bin/python <path>` from the repo root.
- **No tests.** Per `CLAUDE.md`, verification is running the real command. Every task below verifies by running the thing, not by a test suite.
- `model.py` is **not modified**. It is imported as-is.
- Scripts resolve their paths from `Path(__file__).resolve().parent` — never `Path.cwd()`, never a bare relative path.
- `FEMTOCHAT_INPUT_DIR` and `FEMTOCHAT_OUTPUT_DIR` keep working. They are how a smoke run writes somewhere other than the real `output/`.
- Constants, verbatim from the spec: `MAX_STORIES = 200_000`, `STEPS = 10_000`, `BATCH_SIZE = 64`, `LR = 3e-3`, `SAMPLE_EVERY = 2_000`, `SEED = 123`, `CTX_LEN = 128`, `EMB_DIM = 8`, `N_HEADS = 2`, `N_LAYERS = 4`, `DROP_RATE = 0.1`, `PROMPT = "Once upon a time"`.
- `WARMUP_STEPS`, `LOG_EVERY`, `PRINT_EVERY`, `DEVICE` stay as they are — they were never flags.
- Only `output/figures/loss.png` is tracked under `output/`. Everything else there is gitignored scratch.
- Figures are generated, never hand-edited: `make_figures.py` → `output/figures/` → `bash tools/sync_kaggle.sh figures` → `assets/img/femtochat/<folder>/`.
- CI does **not** run `make_figures.py`; it only runs the sync copy. The committed `loss.png` is what gets published.
- `ngram.py` reads `input/TinyStories/{train,val}.bin` and must keep working — it never builds them itself.

## Review Focus

Failure modes the spec implies but no task's tests exercise. Each one gets a verification step in the task that owns the code.

1. **Stale bins after editing `MAX_STORIES`.** The cache is keyed on nothing but presence, so changing the constant and re-running would pair a new vocabulary with ids tokenized against the old one — silently wrong, not an error. The mitigation is the comment on the constant, so the comment must actually name it.
2. **Importing `train.py` must not train.** The smoke tests import `train` to call `prepare()`. If the `if __name__ == "__main__":` guard were lost while restructuring, the import would launch a 10,000-step run.
3. **A leftover run subdirectory beside top-level events.** `EventAccumulator` reads only the directory it is pointed at and does not recurse, so a stray `run-*/` is silently ignored — a reader expecting it to appear gets the wrong curve with no warning.
4. **An empty or absent `output/tensorboard/`.** First-ever run, or a fresh clone, has no events. `make_figures.py` must fail with something a reader can act on rather than a bare traceback.
5. **Two runs into one directory.** Steps repeat and go non-monotonic, producing a curve that is misleading rather than obviously broken.

---

### Task 1: `train.py` constants and no flags

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/train.py`

**Interfaces:**
- Consumes: `WordTokenizer` from `tokenizer.py`; `GPT`, `GPTConfig` from `model.py`. Both unchanged.
- Produces:
  - Module constants: `MAX_STORIES`, `STEPS`, `BATCH_SIZE`, `LR`, `SAMPLE_EVERY`, `SEED`, `CTX_LEN`, `EMB_DIM`, `N_HEADS`, `N_LAYERS`, `DROP_RATE`, `PROMPT`
  - `prepare() -> WordTokenizer` — no parameters
  - `train() -> None` — no parameters
  - Unchanged: `load_tokens(split: str)`, `get_batch(split, batch_size, ctx_len)`, `build_model(vocab_size: int) -> GPT`, `get_lr(step, total, base_lr, min_lr) -> float`, `evaluate_loss(model, x, y) -> float`, `generate(model, tokenizer, prompt, max_new_tokens, temperature=0.8, top_k=40) -> str`

- [ ] **Step 1: Add the constants block**

Replace the module docstring area with two labelled blocks above the existing `SCRIPT_DIR` definitions, holding the values from Global Constraints exactly.

`MAX_STORIES` carries this comment — it is Review Focus 1, and the wording is the whole mitigation:

```python
# Bins are reused whenever the three files exist, so they are not keyed on
# this value. Changing it means deleting input/TinyStories/ by hand, or the
# next run reads ids the new vocabulary no longer means.
MAX_STORIES = 200_000
```

- [ ] **Step 2: Delete `parse_args` and the imports it needed**

Remove `parse_args()` entirely. Drop `import argparse` and `import time` (the latter was only for the run-directory timestamp). Drop `import json` — after Step 3 nothing in this file reads or writes JSON. Keep `os` (`os.environ.get`), `math`, `random`, `numpy`, `torch`, `Path`, and `Iterable`.

- [ ] **Step 3: Simplify `prepare()` and remove `meta.json`**

Signature becomes `prepare() -> WordTokenizer`. It keeps its `DATA_DIR.mkdir(parents=True, exist_ok=True)`, drops the `max_stories`/`rebuild` parameters, and drops `meta.json` entirely — both its read and its write.

The cache test becomes presence-only, over `vocab.json`, `train.bin` and `val.bin`:

```python
if all(path.exists() for path in cached):
    print(f"Using cached bins in {DATA_DIR}")
    return WordTokenizer.load(DATA_DIR / "vocab.json")
```

Everything after that line is unchanged: load both splits through `_load_split`, build the vocabulary from the train split alone at `vocab_size=512`, save `vocab.json`, `_encode` and `tofile` both splits, print the vocabulary size and token counts. `_load_split(split, max_stories)` loses its parameter and reads the `MAX_STORIES` constant.

- [ ] **Step 4: Point `train()` at the constants and one TensorBoard directory**

`train()` loses its `args` parameter; every `args.X` becomes the corresponding constant, with `min_lr = LR / 10` and the seeds drawn from `SEED`. The `SummaryWriter` target becomes:

```python
writer = SummaryWriter(OUTPUT_DIR / "tensorboard")
```

Delete the `run_dir` line, the `f"run-{time.strftime(...)}"` f-string, and the `print(f"TensorBoard run: {run_dir}")` line that followed it. `build_model(vocab_size)` reads `CTX_LEN`, `EMB_DIM`, `N_HEADS`, `N_LAYERS`, `DROP_RATE`; the sampling block passes `PROMPT` and `SAMPLE_EVERY`. The batch size and learning rate come from `BATCH_SIZE` and `LR`.

**Keep the comments that still describe something true** — in particular `# The -1 keeps the last window's target inside the array.` on `get_batch`, the warmup rationale on `get_lr`, the eval-mode rationale on `evaluate_loss`, the `pos_emb` note in `generate`, and the "grad_norm is the pre-clip norm" note. Their neighbours that explain run directories or flags (`# One directory per run, so a directory means exactly one run ...`, the `--rebuild`/`--max-stories` comments) come out.

- [ ] **Step 5: Reduce `__main__` to two calls**

```python
if __name__ == "__main__":
    prepare()
    train()
```

- [ ] **Step 6: Verify the module imports without training**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python - <<'PY'
import sys, time
sys.path.insert(0, "femtochat/2026-12-06-implementation-of-femtochat")
t0 = time.time()
import train
assert time.time() - t0 < 20, "import was slow enough to be training"
assert not hasattr(train, "parse_args"), "parse_args survived"
for name in ("MAX_STORIES", "STEPS", "BATCH_SIZE", "LR", "SAMPLE_EVERY", "SEED",
             "CTX_LEN", "EMB_DIM", "N_HEADS", "N_LAYERS", "DROP_RATE", "PROMPT"):
    assert hasattr(train, name), name
print("ok")
PY
```

Expected: `ok`, in about the time it takes to import torch. This is Review Focus 2.

Then confirm the stale-bins warning actually landed, since it is the only thing standing between a reader and Review Focus 1:

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
grep -B3 "^MAX_STORIES" femtochat/2026-12-06-implementation-of-femtochat/train.py
```

Expected: `MAX_STORIES = 200_000` preceded by a comment saying the bins are not keyed on this value and that changing it means deleting `input/TinyStories/` by hand.

- [ ] **Step 7: Verify the cache branch reuses and does not rewrite**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
ls -l femtochat/input/TinyStories/
femtochat/.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "femtochat/2026-12-06-implementation-of-femtochat")
import train
tok = train.prepare()
print("vocab", tok.vocab_size, "unk", tok.unk_id)
PY
ls -l femtochat/input/TinyStories/
```

Expected: prints `Using cached bins in .../femtochat/input/TinyStories`, then `vocab 512 unk 511`. The two `ls` listings show identical timestamps — the bins were read, not rebuilt.

- [ ] **Step 8: Verify a short run trains, samples, and writes to a temp output**

The constants are the payoff run's, so a real run is 10,000 steps and ~8 minutes. Temporarily lower `STEPS` to `50` and `SAMPLE_EVERY` to `25`, run against a throwaway output directory, then restore both constants:

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
OUT=$(mktemp -d)
FEMTOCHAT_OUTPUT_DIR="$OUT" femtochat/.venv/bin/python \
  femtochat/2026-12-06-implementation-of-femtochat/train.py
echo "--- wrote ---"; find "$OUT" -type f
```

Expected, with `STEPS=50`: `Training on mps for 50 steps.`, a `--- sample ---` block starting `once upon a time`, loss printed at step 0 near `ln 512 ≈ 6.24`, `Saved checkpoint to $OUT/ckpt.pt`, and an `events.out.tfevents.*` file directly under `$OUT/tensorboard` — **not** in a `run-*/` subdirectory. Review Focus 5 is what the flat layout is for; note that a second run into the same directory would interleave.

The temp directory also proves the output root is still overridable. Delete it, and restore `STEPS = 10_000` and `SAMPLE_EVERY = 2_000` before committing — confirm with `grep -n "^STEPS\|^SAMPLE_EVERY" train.py`.

- [ ] **Step 9: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/train.py
git commit -m "$(cat <<'EOF'
Hardcode the toy trainer's constants and drop its flags

train.py is post content, inlined with include_source. The eight
argparse flags, the meta.json cache check and the timestamped run
directories made it a tool rather than something to read.

With MAX_STORIES frozen at the payoff run's value there is no longer
a --max-stories for the cache to be invalidated against, so the cache
check reduces to whether the three files exist.

Co-Authored-By: Claude Code <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: `make_figures.py` reads one directory

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/make_figures.py`

**Interfaces:**
- Consumes: `output/tensorboard/` events written by Task 1's `train()`.
- Produces: `output/figures/loss.png`, regenerated from the migrated payoff run.

- [ ] **Step 1: Migrate the payoff run's events up one level**

`output/tensorboard/` currently holds five `run-*/` subdirectories and no top-level events, which is why the collapse needs a move. The run the post cites is `run-20261221-152830` — the one `REPORT.md` records (3.5096 train / 3.4451 val) and the one the committed `loss.png` was drawn from.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
TB=femtochat/2026-12-06-implementation-of-femtochat/output/tensorboard
mv "$TB"/run-20261221-152830/events.out.tfevents.* "$TB"/
ls -l "$TB"
```

Expected: the event file now sits directly under `tensorboard/` alongside the surviving `run-*/` directories.

Migrating rather than re-running is what preserves both `REPORT.md`'s recorded numbers and the published curve: a fresh run is a different run, and MPS is not bit-reproducible.

The four other `run-*/` directories stay where they are. `EventAccumulator` does not recurse, so they are inert, and leaving them costs nothing — but confirm the migration landed by checking that exactly one `events.out.tfevents.*` is at the top level.

- [ ] **Step 2: Delete `resolve_run` and the argument parser**

Remove `resolve_run` entirely, along with its "newest by directory name, not mtime" comment — that reasoning belonged to the timestamped layout and now describes nothing. Remove the `argparse` block from `main()` and the `import argparse` line.

In `main()`, replace the `resolve_run(args.run)` call with the directory directly:

```python
data = load(TB)
```

Keep the `print(f"read {run_dir.name}")` line only if it is changed to print something meaningful — `TB` has no `.name` worth reading. Print `TB` instead.

- [ ] **Step 3: Give the empty-directory case an actionable error**

Review Focus 4: a fresh clone has no events, and `load()` would raise from inside TensorBoard. Before `load(TB)`, check that the directory holds at least one event file and raise a `FileNotFoundError` naming the path and saying a training run has to happen first. Mirror the wording `resolve_run` used for the same class of problem (`f"no runs in {TB}"` was its shape).

Note the difference from the old behavior deliberately: `resolve_run` compared directory *names*; there are no names to compare now, so the check is for event files.

- [ ] **Step 4: Verify `loss.png` regenerates unchanged**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
git status --short femtochat/2026-12-06-implementation-of-femtochat/output/figures/loss.png
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/make_figures.py
git status --short femtochat/2026-12-06-implementation-of-femtochat/output/figures/loss.png
```

Expected: the first `git status` prints nothing (clean tree). The script prints the run directory it read and the figures destination. The second `git status` also prints nothing — `loss.png` is byte-identical, because the same events are read by the same rendering code. A modified `loss.png` means the wrong events were picked up; check Review Focus 3 before accepting it.

- [ ] **Step 5: Verify the empty-directory error**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
OUT=$(mktemp -d) && mkdir -p "$OUT/tensorboard"
FEMTOCHAT_OUTPUT_DIR="$OUT" femtochat/.venv/bin/python \
  femtochat/2026-12-06-implementation-of-femtochat/make_figures.py 2>&1 | tail -3
rm -rf "$OUT"
```

Expected: a `FileNotFoundError` naming the temp `tensorboard` path, with no matplotlib traceback. This is Review Focus 4.

- [ ] **Step 6: Verify the site's copy still matches**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
bash tools/sync_kaggle.sh figures
git status --short assets/img/femtochat/2026-12-06-implementation-of-femtochat/
```

Expected: the sync reports the post folder, and `git status` prints nothing — the published asset is unchanged, so there is nothing to commit for it.

- [ ] **Step 7: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/make_figures.py
git commit -m "$(cat <<'EOF'
Read the loss curve from a single tensorboard directory

train.py no longer writes run-<timestamp>/ subdirectories, so
resolve_run and its positional run argument have nothing to select
between. The already-rendered loss.png is byte-identical; only the
path the events are read from changed.

Co-Authored-By: Claude Code <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: `REPORT.md` prose

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/REPORT.md`

**Interfaces:**
- Consumes: nothing.
- Produces: nothing. Prose only.

- [ ] **Step 1: Fix the run command**

The "The run" section's command still carries `--max-stories 200000 --sample-every 2000 --steps 10000`. Those flags no longer exist. Replace with the bare command:

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/train.py
```

Add one line noting the run's settings are the constants at the top of `train.py`, so the command reproduces them rather than taking them. Do not touch the results table — the recorded numbers stand.

- [ ] **Step 2: Fix the "Reproducing the figure" section**

It currently documents `make_figures.py run-20261221-152830` and explains that `train.py` gives each run its own `output/tensorboard/run-<timestamp>/` directory so a directory is exactly one run. Both claims are now false.

Replace with the two-command sequence and one sentence stating that `make_figures.py` reads `output/tensorboard/`, that the payoff run's events were moved there, and that a second training run into the same directory interleaves rather than being separately plottable — Review Focus 5, stated where a reader would hit it.

- [ ] **Step 3: Verify no stale flag or path survives**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
grep -n -- "--max-stories\|--steps\|--sample-every\|--rebuild\|--prepare-only\|run-<timestamp>\|run-20261221" \
  femtochat/2026-12-06-implementation-of-femtochat/REPORT.md
```

Expected: no output. The one exception worth checking by eye: the section that says this run's events *are in* `output/tensorboard/run-20261221-152830/` has to be updated to the new location, so a hit on `run-20261221` there is a step not yet done rather than a failure — reword it to name the directory the events now sit in.

- [ ] **Step 4: Verify the site still builds**

Run: `bash tools/test.sh`
Expected: production build completes and htmlproofer reports no broken links.

- [ ] **Step 5: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/REPORT.md
git commit -m "$(cat <<'EOF'
Update the run notes for the flagless trainer

The reproduce section and the figure instructions both documented the
argparse interface and the per-run tensorboard directories. The
recorded numbers are unchanged.

Co-Authored-By: Claude Code <noreply@anthropic.com>
EOF
)"
```

---

## Left open

- Whether the four inert `run-*/` directories under `output/tensorboard/` should be deleted. They are gitignored scratch that nothing reads; the plan leaves them.
- Whether `REPORT.md`'s reproduce section becomes a bare command or keeps its explanation — the spec leaves this to the builder.
