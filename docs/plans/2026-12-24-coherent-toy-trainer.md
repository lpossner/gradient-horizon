# Coherent Toy Trainer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the seven scripts in `femtochat/2026-12-06-implementation-of-femtochat/` one outline, and stop the trainer and the n-gram baseline carrying two copies of the same paths — without changing a single number either of them produces.

**Architecture:** Every script that parses arguments builds its parser inside `main()` and guards with a two-line block; the three library modules keep their demonstration blocks. `train.py`'s bare 4-tuple run config becomes a `RunConfig` NamedTuple, and `ngram.py` imports `DATA_DIR` and `load_tokens` from `train` instead of redeclaring them.

**Tech Stack:** Python 3.11, torch (MPS), numpy, `datasets` 4.5.0, TensorBoard, matplotlib, ruff 0.16. No new dependencies.

**Spec:** `docs/specs/2026-12-24-coherent-toy-trainer-design.md`

## Global Constraints

- Python 3.11 and the project venv. Commands run as `femtochat/.venv/bin/python <path>`, from the repo root or the post folder — both must work.
- **No tests.** Per `CLAUDE.md`, verification is running the real command. Every task below verifies by running the thing.
- `tokenizer.py`, `model.py` and `sample.py` are **not modified**. Their trees must come out byte-identical.
- Scripts resolve paths from `Path(__file__).resolve().parent` — never `Path.cwd()`, never a bare relative path.
- `FEMTOCHAT_INPUT_DIR` and `FEMTOCHAT_OUTPUT_DIR` keep working. `sweep.py` is the only thing that sets them.
- The four run configs, verbatim: `baseline` = `(1_000, 8, 2, 4)`, `vocab` = `(4_000, 8, 2, 4)`, `params` = `(1_000, 128, 8, 6)`, `both` = `(4_000, 128, 8, 6)`, as `(vocab_size, emb_dim, n_heads, n_layers)`.
- `--config` **stays**. `sweep.py` spawns `train.py` with it.
- Figures are generated, never hand-edited. Only `output/figures/*.png` is tracked under `output/`.
- The payoff run's events in `output/tensorboard/baseline/` must not be appended to. Any run started during verification points `FEMTOCHAT_OUTPUT_DIR` at a scratch directory.

## Review Focus

Failure modes the spec implies but no task's tests exercise. Each gets a verification step in the task that owns the code.

1. **A mis-ordered `RunConfig`.** Reordering the fields while tidying silently swaps `emb_dim` and `n_heads`; `model.py`'s `dim_out % num_heads == 0` assert catches only some combinations. Pinned by the positional assertion in Task 2.
2. **`import train` launching a training run.** `ngram.py` now imports `train` at module scope, so losing the `__main__` guard while extracting `main()` turns `ngram.py` into a 10,000-step run. Task 2 checks it directly; Task 3's baseline diff would catch it as stray output.
3. **`--config` disappearing from the CLI.** `sweep.py` spawns `train.py --config <label>`; a break surfaces as a subprocess failure hours into a sweep, not at edit time. Task 4's dry run catches it.
4. **`ngram.py` silently losing `FEMTOCHAT_INPUT_DIR`.** It keeps the variable only because `train.py`'s resolution is untouched; a wrong corpus root yields a plausible-looking but wrong cross-entropy. Task 3 checks it against a non-default root.
5. **`make_figures.py` writing relative to cwd.** The `print` moves; `FIGURES_DIR` and `os.makedirs` must not move with it, or running from the repo root writes the plot into the wrong directory. Task 5 runs it from both directories.

---

### Task 1: Snapshot the pre-refactor state and capture baselines

Nothing later in this plan can be verified without a real "before". This task produces it. Nothing is committed here.

**Files:**
- Create: `/tmp/femtochat-coherence/before/` (scratch, outside the repo)
- Create: `/tmp/femtochat-coherence/compare.py` (scratch, outside the repo)

**Interfaces:**
- Produces: `before/` holding the seven scripts as they are now; `baseline/` holding captured command output; `compare.py` used by every later task.

- [ ] **Step 1: Commit the current working tree, so the refactor is a reviewable diff**

The tree already carries uncommitted work: the comment/style pass on all seven scripts, the `known-first-party` addition to `femtochat/pyproject.toml`, and the new design doc. Commit it as-is, on its own, before touching anything.

```bash
git add femtochat/ docs/
git commit -m "Normalize femtochat's script style and pin ruff's import classification

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

- [ ] **Step 2: Snapshot the seven scripts**

Copy the **working tree** copies, not `git show HEAD:` — the refactor's baseline is the state immediately before it.

```bash
mkdir -p /tmp/femtochat-coherence/before /tmp/femtochat-coherence/baseline
cp femtochat/2026-12-06-implementation-of-femtochat/*.py /tmp/femtochat-coherence/before/
```

- [ ] **Step 3: Capture the baseline's numbers**

Run from the repo root. Takes a couple of minutes — it fits the n-gram table on the full 42.8M-token train split to tune `lam`.

```bash
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/ngram.py \
  --order 4 --sweep --max-tokens 40000 \
  > /tmp/femtochat-coherence/baseline/ngram.txt 2>&1
```

Expected tail — orders 1–4:

```
    1   1.000         5.0869       161.9
    2   0.999         3.2204        25.0
    3   0.950         2.5822        13.2
    4   0.700         2.3416        10.4
```

- [ ] **Step 4: Capture the CLI surfaces**

```bash
P=femtochat/2026-12-06-implementation-of-femtochat
femtochat/.venv/bin/python $P/sweep.py --dry-run > /tmp/femtochat-coherence/baseline/dry-run.txt 2>&1
femtochat/.venv/bin/python $P/train.py --help  > /tmp/femtochat-coherence/baseline/train-help.txt 2>&1
```

- [ ] **Step 5: Hash the committed figures' pixels**

Raw PNG bytes carry encoder metadata; the comparison is on decoded pixels.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python - <<'PY'
import hashlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.image as mpimg
for name in ("loss", "ablation"):
    p = f"femtochat/2026-12-06-implementation-of-femtochat/output/figures/{name}.png"
    px = mpimg.imread(p)
    print(name, hashlib.sha256(px.tobytes()).hexdigest())
PY
```

Record both hashes in the task's notes; Task 5 compares against them.

- [ ] **Step 6: Write the comparison script**

`/tmp/femtochat-coherence/compare.py`. It takes a file path, parses it twice — once from `before/`, once from the working tree — normalizes both, and reports the difference. The normalizer is the whole of it:

```python
import ast
from pathlib import Path

def normalize(src: str) -> ast.Module:
    """Parse, then erase everything this refactor is allowed to change."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and body:
            first = body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                node.body = body[1:] or [ast.Pass()]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.returns = None
            node.type_comment = None
            for arg in list(node.args.args) + list(node.args.kwonlyargs) + list(node.args.posonlyargs):
                arg.annotation = None
    for node in ast.walk(tree):
        for field, value in ast.iter_fields(node):
            if isinstance(value, list):
                setattr(node, field, [s for s in value if not isinstance(s, ast.AnnAssign)])
    return tree
```

Report, per file: the top-level function and class names **added**, **removed**, and **whose normalized body changed**, plus a unified diff of the module-level statements (imports and assignments). Names come from `tree.body` filtered to `FunctionDef`/`ClassDef`; module-level statements are the rest.

- [ ] **Step 7: Run it against an unmodified tree**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python /tmp/femtochat-coherence/compare.py
```

Expected: `7 files, no differences`. If it reports anything, the normalizer is wrong — fix it here, while nothing has been refactored, not later when a real difference is masked.

---

### Task 2: `train.py`

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/train.py`

**Interfaces:**
- Consumes: `compare.py` and `before/` from Task 1.
- Produces: `RunConfig`, `CONFIGS`, `DATA_DIR`, `load_tokens`, `GPTConfig`, `prepare`, `train`, `main` — all at module scope, for Task 3 and Task 4.

- [ ] **Step 1: Add `RunConfig` and rebuild `CONFIGS`**

`from typing import NamedTuple, cast`. The class goes above `CONFIGS`, which keeps its comment trimmed to what the class does not say on its own.

```python
class RunConfig(NamedTuple):
    vocab_size: int
    emb_dim: int
    n_heads: int
    n_layers: int


CONFIGS: dict[str, RunConfig] = {
    "baseline": RunConfig(vocab_size=1_000, emb_dim=8, n_heads=2, n_layers=4),
    "vocab": RunConfig(vocab_size=4_000, emb_dim=8, n_heads=2, n_layers=4),
    "params": RunConfig(vocab_size=1_000, emb_dim=128, n_heads=8, n_layers=6),
    "both": RunConfig(vocab_size=4_000, emb_dim=128, n_heads=8, n_layers=6),
}
```

- [ ] **Step 2: Move the parser into `main()`**

Delete `build_parser()` and `parse_args()`. Add, after `train()`:

```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Train one run of the ablation.")
    parser.add_argument(
        "--config",
        choices=list(CONFIGS),
        default="baseline",
        help="which ablation run to train; writes to output/tensorboard/<config>/",
    )
    args = parser.parse_args()

    preset = CONFIGS[args.config]
    prepare(preset)
    train(preset, args.config)
```

The `--config` definition and its help string are copied verbatim — `sweep.py` and the ablation plan both describe that path.

- [ ] **Step 3: Reduce the guard to two lines**

```python
if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Update the three `preset` signatures, and stop unpacking in `build_model`**

`prepare(preset: RunConfig)`, `train(preset: RunConfig, label: str) -> None`, `build_model(preset: RunConfig) -> GPT`. `prepare` reads `preset.vocab_size`; `build_model` reads `preset.vocab_size`, `preset.emb_dim`, `preset.n_heads`, `preset.n_layers` directly, dropping the four-way unpack.

- [ ] **Step 5: Retag `load_tokens`' return type**

`def load_tokens(split: str) -> np.memmap:` — it returns a memmap, and Task 3's docstring depends on it.

- [ ] **Step 6: Diff the tree**

```bash
femtochat/.venv/bin/python /tmp/femtochat-coherence/compare.py train.py
```

Expected, exactly:

```
train.py
  added:    RunConfig, main
  removed:  build_parser, parse_args
  changed:  CONFIGS, build_model, prepare, train
```

`load_tokens` must **not** appear under `changed` — its only edit is the return annotation, which the normalizer erases. If it shows up, something other than the annotation moved.

- [ ] **Step 7: Pin the config, positionally**

Catches Review Focus 1 — a reordered field declaration. Tuple equality compares positionally, so this fails if the field **order** is wrong, not just the values.

```bash
femtochat/.venv/bin/python -c "
import sys; sys.path.insert(0, 'femtochat/2026-12-06-implementation-of-femtochat')
from train import CONFIGS
assert CONFIGS['baseline'] == (1_000, 8, 2, 4), CONFIGS['baseline']
assert CONFIGS['vocab']    == (4_000, 8, 2, 4), CONFIGS['vocab']
assert CONFIGS['params']   == (1_000, 128, 8, 6), CONFIGS['params']
assert CONFIGS['both']     == (4_000, 128, 8, 6), CONFIGS['both']
print('configs OK')
"
```

- [ ] **Step 8: Check that importing `train` does not train**

Catches Review Focus 2. Imports must return promptly and print nothing.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
time femtochat/.venv/bin/python -c "
import sys; sys.path.insert(0, 'femtochat/2026-12-06-implementation-of-femtochat')
import train
print('imported cleanly')
"
```

Expected: `imported cleanly`, and no `Training ... steps` line. If a run starts, the guard is gone — stop and fix it.

- [ ] **Step 9: Run the loop end to end on a scratch copy**

Copy `train.py` to `/tmp/femtochat-coherence/scratch/`, set `STEPS = 3` and `SAMPLE_EVERY = 1` there, and point the output somewhere disposable so `output/tensorboard/baseline/` is never touched.

```bash
mkdir -p /tmp/femtochat-coherence/scratch /tmp/femtochat-coherence/run-out
cp femtochat/2026-12-06-implementation-of-femtochat/{train,model,sample,tokenizer}.py /tmp/femtochat-coherence/scratch/
sed -i '' 's/^STEPS = 10_000/STEPS = 3/; s/^SAMPLE_EVERY = 2_000/SAMPLE_EVERY = 1/' /tmp/femtochat-coherence/scratch/train.py
FEMTOCHAT_OUTPUT_DIR=/tmp/femtochat-coherence/run-out \
  femtochat/.venv/bin/python /tmp/femtochat-coherence/scratch/train.py
```

Expected: `Using cached bins`, three steps, a `--- sample ---` block, `Saved checkpoint`, exit 0. This exercises `prepare()`'s cache branch, the loop, `log_step`, `sample_now` and the checkpoint write.

- [ ] **Step 10: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/train.py
git commit -m "Give train.py a main() and a RunConfig for its run configs

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: `ngram.py`

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/ngram.py`

**Interfaces:**
- Consumes: `train.DATA_DIR`, `train.load_tokens` from Task 2.
- Produces: nothing new. `cross_entropy` and `tune_lambda` are unchanged.

- [ ] **Step 1: Import the shared path and loader**

Delete the `SCRIPT_DIR`, `INPUT_DIR` and `DATA_DIR` assignments and the local `load_tokens`. Add, in the local-import block:

```python
from train import DATA_DIR, load_tokens
```

`vocab_size_from_bins()` keeps its body unchanged — it already reads `DATA_DIR / "vocab.json"`, now the imported one.

- [ ] **Step 2: Drop `os` and `Path` from the imports**

Both become unused: `os` existed only for `FEMTOCHAT_INPUT_DIR`, and `Path` only for the deleted `SCRIPT_DIR`/`INPUT_DIR`/`DATA_DIR` assignments. `vocab_size_from_bins` still writes `DATA_DIR / "vocab.json"`, but `DATA_DIR` arrives already resolved, so no `Path` call remains. `argparse`, `json`, `NamedTuple`, `Self` and `np` all stay.

- [ ] **Step 3: Diff the tree**

```bash
femtochat/.venv/bin/python /tmp/femtochat-coherence/compare.py ngram.py
```

Expected: no change to any top-level function or class. The module-level diff is the four deleted assignments and the import block. **`main`, `NGramTable`, `Counts`, `vocab_size_from_bins`, `max_order_for`, `logprob`, `tune_lambda` and `cross_entropy` must all be absent from `changed`** — this file's arithmetic is not being touched.

- [ ] **Step 4: Reproduce the baseline's numbers**

Same command as Task 1, Step 3. The four cross-entropy values must match `/tmp/femtochat-coherence/baseline/ngram.txt` exactly, not approximately.

```bash
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/ngram.py \
  --order 4 --sweep --max-tokens 40000 > /tmp/femtochat-coherence/after-ngram.txt 2>&1
diff /tmp/femtochat-coherence/baseline/ngram.txt /tmp/femtochat-coherence/after-ngram.txt && echo IDENTICAL
```

- [ ] **Step 5: Check the env var still reaches the bins**

Catches Review Focus 4. A wrong corpus root produces a plausible cross-entropy, so this compares the resolved path rather than the score.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
FEMTOCHAT_INPUT_DIR=$PWD/femtochat/input/v4000 femtochat/.venv/bin/python -c "
import sys; sys.path.insert(0, 'femtochat/2026-12-06-implementation-of-femtochat')
import ngram; print('DATA_DIR =', ngram.DATA_DIR)
"
```

Expected: `.../femtochat/input/v4000/TinyStories`. Rerun with the variable unset and expect `.../femtochat/input/TinyStories`.

- [ ] **Step 6: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/ngram.py
git commit -m "Read the baseline's bins from train.py instead of a second copy

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: `sweep.py`

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/sweep.py`

**Interfaces:**
- Consumes: `train.CONFIGS` whose values are `RunConfig`s from Task 2.
- Produces: nothing new. `build_argv`, `build_env`, `root_problem` and the refusal messages are unchanged.

- [ ] **Step 1: Inline `parse_args()` into `main()`**

Delete the `parse_args()` function. Its two `add_argument` calls and `parse_args()` move to the top of `main()`, after the `sys.stdout.reconfigure` block, and `args` is bound there. The parser's `description=__doc__` stays — that is what makes `--help` print the module docstring.

- [ ] **Step 2: Read the config attribute**

`config_vocab_sizes()` returns `{label: preset.vocab_size for label, preset in train.CONFIGS.items()}`. Its comment about reading from `train.CONFIGS` still applies and stays.

- [ ] **Step 3: Diff the tree**

```bash
femtochat/.venv/bin/python /tmp/femtochat-coherence/compare.py sweep.py
```

Expected: `parse_args` removed, `main` changed, `config_vocab_sizes` changed. Nothing else — `refuse`, `check_interpreter`, `event_files`, `build_env`, `build_argv`, `recorded_vocab_size` and `root_problem` must be absent from `changed`.

- [ ] **Step 4: Compare the dry run against the baseline**

Catches Review Focus 3. `--dry-run` prints the argv it would spawn, so this is the check that `train.py --config` still exists and the corpus roots are unmoved.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/sweep.py \
  --dry-run > /tmp/femtochat-coherence/after-dry-run.txt 2>&1
echo "exit=$?"
diff /tmp/femtochat-coherence/baseline/dry-run.txt /tmp/femtochat-coherence/after-dry-run.txt && echo IDENTICAL
```

Expected: `IDENTICAL`, exit 0. Three runs plus the `Skipping 'baseline'` line — do not hardcode a count.

- [ ] **Step 5: Compare `--help`**

```bash
diff /tmp/femtochat-coherence/baseline/train-help.txt \
  <(femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/train.py --help) \
  && echo IDENTICAL
```

Expected: `IDENTICAL` — same four `--config` choices, same help text.

- [ ] **Step 6: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/sweep.py
git commit -m "Inline the sweep's argument parser and read RunConfig fields by name

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: `make_figures.py`

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/make_figures.py`

**Interfaces:**
- Consumes: `train.CONFIGS` (unchanged usage — the module-level `assert` compares key sets).
- Produces: nothing new.

- [ ] **Step 1: Move the closing print into `main()`**

`print(f"figures written to {FIGURES_DIR}")` currently sits in the `__main__` guard, after the `main()` call. Move it to the end of `main()`'s body and reduce the guard to `main()`. Nothing else in the file moves — in particular `FIGURES_DIR`, `TB` and `os.makedirs(FIGURES_DIR, exist_ok=True)` stay where they are.

- [ ] **Step 2: Diff the tree**

```bash
femtochat/.venv/bin/python /tmp/femtochat-coherence/compare.py make_figures.py
```

Expected: `main` changed, and nothing else. `style`, `finish`, `panel`, `label_ends`, `loss_fig`, `ablation_fig` and `load` must be absent from `changed`.

- [ ] **Step 3: Regenerate in place and compare pixels**

Catches Review Focus 5 and the "published artifact" anti-goal. `FIGURES_DIR` derives from `FEMTOCHAT_OUTPUT_DIR`, so pointing that at a copy writes the plots into the copy and proves nothing — this runs in place, then restores if anything moved.

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
P=femtochat/2026-12-06-implementation-of-femtochat
cp $P/output/figures/loss.png $P/output/figures/ablation.png /tmp/femtochat-coherence/baseline/
femtochat/.venv/bin/python $P/make_figures.py
```

Then re-run Task 1 Step 5's hashing block. Both hashes must equal the recorded ones.

- [ ] **Step 4: Restore the originals if the hashes differ**

```bash
cp /tmp/femtochat-coherence/baseline/loss.png /tmp/femtochat-coherence/baseline/ablation.png \
   femtochat/2026-12-06-implementation-of-femtochat/output/figures/
git diff --stat femtochat/2026-12-06-implementation-of-femtochat/output/figures/
```

Expected: no diff. A non-empty diff means the plot is not reproducible and is a finding to report, not something to commit.

- [ ] **Step 5: Run it from both directories**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon && femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/make_figures.py
cd femtochat/2026-12-06-implementation-of-femtochat && ../../femtochat/.venv/bin/python make_figures.py
```

Expected: both print `figures written to .../output/figures` with the same absolute path.

- [ ] **Step 6: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/make_figures.py
git commit -m "Print the figure path from main() rather than the guard

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: Whole-folder pass

The per-file checks each proved one file in isolation. This one proves the folder agrees with itself.

**Files:**
- Modify: none. This task only verifies, and fixes if something is wrong.

**Interfaces:**
- Consumes: every earlier task.

- [ ] **Step 1: Diff all seven trees at once**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python /tmp/femtochat-coherence/compare.py
```

Expected: the three library modules report no differences; `train.py`, `ngram.py`, `sweep.py` and `make_figures.py` report exactly the deltas listed in the design's table, and nothing beyond them.

- [ ] **Step 2: Run ruff from both directories**

The config exists because these two disagreed.

```bash
R=$PWD/femtochat/.venv/bin/ruff
(cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon && $R check femtochat/2026-12-06-implementation-of-femtochat/ && $R format --check femtochat/2026-12-06-implementation-of-femtochat/)
(cd femtochat/2026-12-06-implementation-of-femtochat && $R check . && $R format --check .)
```

Expected: `All checks passed!` and `8 files already formatted` from both.

- [ ] **Step 3: Run every entry point**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon/femtochat/2026-12-06-implementation-of-femtochat
for f in tokenizer.py model.py sample.py; do printf '%-14s ' $f; ../../femtochat/.venv/bin/python $f >/dev/null && echo OK || echo FAIL; done
../../femtochat/.venv/bin/python ngram.py --order 2 --max-tokens 20000
../../femtochat/.venv/bin/python train.py --help >/dev/null && echo "train --help OK"
```

Expected: three `OK`s, a two-row n-gram table, and `train --help OK`.

- [ ] **Step 4: Confirm nothing outside the folder moved**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
git status --short
git diff --stat HEAD~4 -- . ':!docs' ':!femtochat/2026-12-06-implementation-of-femtochat'
```

Expected: no tracked file outside `femtochat/2026-12-06-implementation-of-femtochat/` and `docs/` is modified. `output/figures/` must be clean.

- [ ] **Step 5: Report rather than fix**

If any check above fails, report which one, with its output, rather than adjusting the check to pass. The design's whole point is that a behaviour change is caught here; a check edited to go green is worse than one that fails.
