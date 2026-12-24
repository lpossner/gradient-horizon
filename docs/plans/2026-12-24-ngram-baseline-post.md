# The n-gram Baseline Post Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the n-gram model its own post folder, holding the readable `ngram.py` that the post inlines and a `REPORT.md` recording the eight numbers that post's headline table quotes.

**Architecture:** Three moves and one new file. The readable `ngram_simple.py` leaves the implementation folder for `femtochat/2026-12-24-the-n-gram-baseline/ngram.py` and gains its own path resolution, so it no longer imports `train.py` and no longer needs `torch` or `datasets` to run. The packed `ngram.py` leaves for `femtochat/_archive/scripts/`, kept as the provenance of the recorded numbers. A new `REPORT.md` carries the table and the command, because the eight numbers currently exist nowhere tracked.

**Tech Stack:** Python 3.11, stdlib only (`argparse`, `json`, `math`, `collections.Counter`) plus `numpy` for the memmap, ruff 0.16.

**Spec:** `docs/specs/2026-12-24-blog-arc-design.md` (the arc; this plan is post 1's slice). The moved file's design is `docs/specs/2026-12-24-ngram-simple-design.md`.

## Global Constraints

- **No tests.** Per `CLAUDE.md`, verification is running the real command. Every task below verifies by running the thing.
- **No `_posts/` file is created by this plan.** The author writes every post. A dated file with an empty body publishes an empty page — the defect `docs/specs/2026-12-24-blog-arc-design.md` exists to fix.
- **Paths resolve from the script's own location, never the cwd.** `CLAUDE.md`: "Every script resolves `input/` and `output/` from its own location… Do not reintroduce `Path.cwd()` or bare relative paths." `FEMTOCHAT_INPUT_DIR` overrides it.
- **The moved file's path rule is copied verbatim from `train.py`, not reinvented.** `train.py:53-58,144-145` is the source; changing the rule is a different task.
- **`ruff check` and `ruff format --check` must pass from the repo root and from each post folder.** `femtochat/pyproject.toml`'s `known-first-party` list stays as it is.
- **Commits land on the current branch**, `tinystories-toy-trainer`. End each message with the `Co-Authored-By: Claude Code <noreply@anthropic.com>` trailer.
- **The prose is the author's.** No task writes post content.

## Review Focus

The failure modes this plan can introduce that no task's happy-path run exercises. Each gets its test in the task named beside it.

1. **A relative `FEMTOCHAT_INPUT_DIR` (Task 2).** `train.py` feeds the env value straight into `Path(...)` with no resolution, so a relative value resolves against the caller's cwd. A reasonable person expects the script's own folder. The moved file must inherit `train.py`'s rule exactly — not silently fix it here and differ from the rest of the repo.
2. **The `v4000` override (Task 2).** A hardcoded `TinyStories` would keep scoring the V=1000 bins and print entirely plausible numbers for the wrong corpus. The printed `vocabulary size` line is what catches it.
3. **A bins directory missing `vocab.json` or a `.bin` (Task 2).** Must raise a file-not-found naming the path, not a bare `KeyError` from the JSON or an opaque memmap error.
4. **No `train.py` beside the moved file (Task 2).** A residual `from train import …` must fail loudly. The move's whole point is that this file stands alone.
5. **Launching from any cwd (Task 2).** The `bins` header must print the same absolute path from the repo root, from the post folder, and from `/tmp`.

---

### Task 1: Record the design and this plan

**Files:**
- Create: `docs/specs/2026-12-24-blog-arc-design.md` (already written, untracked)
- Create: `docs/plans/2026-12-24-ngram-baseline-post.md` (this file)

**Interfaces:**
- Consumes: nothing.
- Produces: the two documents every later task cites.

- [ ] **Step 1: Confirm the tree holds only these two untracked files**

Run: `git status --short`

Expected: exactly two `??` lines, the spec and this plan. Anything else is a change this plan did not make — stop and report it rather than committing it.

- [ ] **Step 2: Commit**

```bash
git add docs/specs/2026-12-24-blog-arc-design.md docs/plans/2026-12-24-ngram-baseline-post.md
git commit -m "Plan the blog arc around the n-gram baseline

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: Move the readable n-gram into the post's folder as `ngram.py`

**Files:**
- Create: `femtochat/2026-12-24-the-n-gram-baseline/` (the post's folder)
- Move: `femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py` → `femtochat/2026-12-24-the-n-gram-baseline/ngram.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `femtochat/2026-12-24-the-n-gram-baseline/ngram.py`, runnable as `femtochat/.venv/bin/python <path>/ngram.py --order 4 --sweep --max-tokens 40000`, printing the header line `bins <absolute DATA_DIR>` and then a table with columns `order  lam  cross-entropy  perplexity`. `NGramTable(order, vocab_size, lam=0.5, k=0.1)`, `.fit(tokens)`, `.logprob(tokens)`, `.cross_entropy(tokens)`, and the module's `tune_lambda(order, train, holdout_frac, k, vocab_size)` keep their signatures — post 1 inlines this file and names them.

- [ ] **Step 1: Create the folder and move the file, renaming it**

```bash
mkdir -p femtochat/2026-12-24-the-n-gram-baseline
git mv femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py \
       femtochat/2026-12-24-the-n-gram-baseline/ngram.py
```

- [ ] **Step 2: Replace the import with the file's own path block**

`from train import DATA_DIR, load_tokens` goes. The import block becomes exactly this, so ruff's isort needs no fix-up later:

```python
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Self

import numpy as np
```

Below the `LAMBDA_CANDIDATES` constant, add — copied verbatim in shape from `train.py:53-58,144-145`:

```python
SCRIPT_DIR = Path(__file__).resolve().parent
# The corpus is shared by every post and lives beside the post folders, not
# inside one.
INPUT_DIR = Path(os.environ.get("FEMTOCHAT_INPUT_DIR", SCRIPT_DIR.parent / "input"))
DATA_DIR = INPUT_DIR / "TinyStories"


def load_tokens(split: str) -> np.memmap:
    return np.memmap(DATA_DIR / f"{split}.bin", dtype=np.uint16, mode="r")
```

No `OUTPUT_DIR`: this file writes nothing.

- [ ] **Step 3: Fix the comment that now names this file**

The `__init__` guard's comment reads "…`ngram.py` accepts this and returns an `inf` table; refusing beats a crash." That was true when this file was `ngram_simple.py` and `ngram.py` was the packed one. After the rename this file *is* `ngram.py`, so the sentence points at itself. Reword it to name the packed file by its new home — `femtochat/_archive/scripts/ngram.py` — and keep the reason.

Confirm there is no other self-reference: `grep -n "ngram_simple\|ngram\.py" femtochat/2026-12-24-the-n-gram-baseline/ngram.py` should return only that comment and the module docstring if it names the file.

- [ ] **Step 4: Run it from the repo root and confirm the eight numbers**

Run, from the repo root:

```bash
femtochat/.venv/bin/python femtochat/2026-12-24-the-n-gram-baseline/ngram.py \
  --order 4 --sweep --max-tokens 40000
```

Expected: the header `bins /Users/lpossner/Projects/lpossner.github.io/gradient-horizon/femtochat/input/TinyStories`, `vocabulary size 1000`, then orders 1–4 at 5.0869 / 3.2204 / 2.5822 / 2.3416 with `lam` 1.000 / 0.999 / 0.950 / 0.700. **These match to four decimals because the file is intended to be unchanged in behaviour** — it agreed with the packed file on 2026-12-24 (`docs/specs/2026-12-24-blog-arc-design.md`, Verification §2). A different number here means the path block changed the corpus, not that the model drifted: stop and report.

**Review Focus 4.** A leftover `from train import …` fails here with `ModuleNotFoundError: No module named 'train'`, since no `train.py` sits beside this file. That failure is the point of the move — fix the import rather than adding the old folder to the path.

- [ ] **Step 5: Run it from the post folder and from `/tmp`**

Run the same command with the absolute script path from each directory. **Review Focus 5.** Expected: the identical `bins …` header in all three, because `SCRIPT_DIR` is `Path(__file__).resolve().parent`.

- [ ] **Step 6: Score the V=4000 bins**

Run, from the repo root:

```bash
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v4000" femtochat/.venv/bin/python \
  femtochat/2026-12-24-the-n-gram-baseline/ngram.py --order 4 --sweep --max-tokens 40000
```

Expected: `vocabulary size 4000`, and 5.5626 / 3.5213 / 2.8457 / 2.6381. **Review Focus 2.** The `vocabulary size` line is the check that the override reached the bins; a hardcoded `TinyStories` would print 1000 here and silently score the wrong corpus.

- [ ] **Step 7: Confirm a relative override still follows `train.py`'s rule**

Run, from `/tmp`, with a relative value:

```bash
FEMTOCHAT_INPUT_DIR=femtochat/input femtochat/.venv/bin/python \
  /Users/lpossner/Projects/lpossner.github.io/gradient-horizon/femtochat/2026-12-24-the-n-gram-baseline/ngram.py --order 2 --max-tokens 1000
```

**Review Focus 1.** Expected: it fails, because from `/tmp` the relative path resolves to `/tmp/femtochat/input`, and the error names that path. The same command from the repo root succeeds. Record the observed behaviour in the commit message; do **not** change the rule here — `train.py` behaves the same way, and this file must not be the one place in the repo that differs.

- [ ] **Step 8: Confirm the missing-file errors name the path**

**Review Focus 3.** Run with the override pointed at an empty directory:

```bash
mkdir -p /tmp/femtochat-empty && FEMTOCHAT_INPUT_DIR=/tmp/femtochat-empty \
  femtochat/.venv/bin/python femtochat/2026-12-24-the-n-gram-baseline/ngram.py --order 1 --max-tokens 10
```

Expected: `FileNotFoundError` naming `/tmp/femtochat-empty/TinyStories/vocab.json`. A `KeyError` from `json.loads` or a bare memmap error means `main()` reads the JSON before checking the path — the error must name what is missing.

- [ ] **Step 9: Lint and format, from both directories**

```bash
femtochat/.venv/bin/python -m ruff check femtochat/2026-12-24-the-n-gram-baseline/ && \
femtochat/.venv/bin/python -m ruff format --check femtochat/2026-12-24-the-n-gram-baseline/
cd femtochat && .venv/bin/python -m ruff check 2026-12-24-the-n-gram-baseline/ && \
  .venv/bin/python -m ruff format --check 2026-12-24-the-n-gram-baseline/
```

Expected: `All checks passed!` and `1 file already formatted` from both roots. `known-first-party` needs no change — the file no longer imports any sibling module.

- [ ] **Step 10: Commit**

```bash
git add femtochat/2026-12-24-the-n-gram-baseline/ femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py
git commit -m "Move the readable n-gram into the n-gram post's folder

It carries its own paths now, so it runs without train.py, torch or
datasets.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: Archive the packed n-gram

**Files:**
- Move: `femtochat/2026-12-06-implementation-of-femtochat/ngram.py` → `femtochat/_archive/scripts/ngram.py`

**Interfaces:**
- Consumes: Task 2's file, which becomes the reproduction path for the numbers the archived file produced.
- Produces: `femtochat/_archive/scripts/ngram.py`, tracked, not runnable in place.

- [ ] **Step 1: Record the packed file's hash before the move**

```bash
shasum -a 256 femtochat/2026-12-06-implementation-of-femtochat/ngram.py
```

Keep the value; Step 3 compares against it.

- [ ] **Step 2: Move it**

```bash
mkdir -p femtochat/_archive/scripts
git mv femtochat/2026-12-06-implementation-of-femtochat/ngram.py \
       femtochat/_archive/scripts/ngram.py
```

The filename is deliberately unchanged: the recorded commands keep it, and it is the only `ngram.py` under `_archive/`.

- [ ] **Step 3: Confirm the file is byte-identical and that its import no longer resolves**

```bash
shasum -a 256 femtochat/_archive/scripts/ngram.py
git status --short
```

Expected: the hash matches Step 1, and `git status` shows a rename (`R`) rather than a delete plus an add.

Then confirm the accepted consequence:

```bash
cd /tmp && /Users/lpossner/Projects/lpossner.github.io/gradient-horizon/femtochat/.venv/bin/python \
  /Users/lpossner/Projects/lpossner.github.io/gradient-horizon/femtochat/_archive/scripts/ngram.py --order 2 --max-tokens 1000
```

Expected: `ModuleNotFoundError: No module named 'train'`. This is the redesign, not a defect: the file is kept as the provenance of the recorded numbers, and Task 2's file reproduces those numbers. Record the failure in the commit message so the next reader does not "fix" it.

- [ ] **Step 4: Lint and format**

```bash
femtochat/.venv/bin/python -m ruff check femtochat/_archive/scripts/ && \
femtochat/.venv/bin/python -m ruff format --check femtochat/_archive/scripts/
```

Expected: `All checks passed!` and `1 file already formatted` — the file is unchanged, so it must still pass where it lands. If ruff reports a missing `known-first-party` entry, that is a config change this plan does not contain: stop and report.

- [ ] **Step 5: Commit**

```bash
git add femtochat/_archive/scripts/ femtochat/2026-12-06-implementation-of-femtochat/ngram.py
git commit -m "Archive the packed n-gram as the recorded numbers' provenance

It is byte-identical and no longer resolves its import from train, which
is accepted: the readable n-gram reproduces the same eight numbers.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: Post 1's `REPORT.md`

**Files:**
- Create: `femtochat/2026-12-24-the-n-gram-baseline/REPORT.md`

**Interfaces:**
- Consumes: Task 2's `ngram.py` and its two verified runs.
- Produces: the tracked home of the eight numbers the post's table quotes.

- [ ] **Step 1: Write the file**

Its content, in the house style of `femtochat/2026-12-06-implementation-of-femtochat/REPORT.md` — a title, a short statement of what this records, then the numbers:

- **What it records:** the n-gram sweep behind the post's table, at both vocabularies.
- **The command**, as two copy-pasteable blocks, each with the full script path and `FEMTOCHAT_INPUT_DIR` absolute:

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input" femtochat/.venv/bin/python \
  femtochat/2026-12-24-the-n-gram-baseline/ngram.py --order 4 --sweep --max-tokens 40000
```

and the same with `$PWD/femtochat/input/v4000` for the V=4000 row set.

- **The two tables**, one row per order, columns `order`, `lam`, `cross-entropy`, `perplexity`, at V=1000 and V=4000.
- **Which file produced them:** `femtochat/2026-12-24-the-n-gram-baseline/ngram.py`. The packed file that produced the original V=1000 numbers moved to `femtochat/_archive/scripts/ngram.py` on 2026-12-24 and no longer runs in place; the two agreed exactly on the same command, including the tuned `lam` values, when checked on 2026-12-24.
- **What is not recorded here:** the transformer's losses. They are in the implementation folder's `REPORT.md`.

- [ ] **Step 2: Verify the tables against a fresh run, not against themselves**

Run both commands from Step 1, tee-ing each to a temp file, then compare the four numeric rows to the tables in `REPORT.md`:

```bash
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input" femtochat/.venv/bin/python \
  femtochat/2026-12-24-the-n-gram-baseline/ngram.py --order 4 --sweep --max-tokens 40000 \
  | tail -4 | tee /tmp/ngram_v1000_recheck.txt
```

Expected: every number in the run appears in `REPORT.md` unchanged, and `REPORT.md` contains no number the run did not print. A mismatch is a corrected table, not a corrected run.

- [ ] **Step 3: Commit**

```bash
git add femtochat/2026-12-24-the-n-gram-baseline/REPORT.md
git commit -m "Record the n-gram sweep's numbers in a tracked REPORT.md

They existed only in a terminal transcript, so the post's headline table
had no committed provenance.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## The post skeleton (for the author)

Recorded here rather than committed as a file, per the design: the author writes the post. This is the structure `docs/specs/2026-12-24-blog-arc-design.md` plans, as headings and includes.

Front matter: `title: "The n-gram baseline"`, `date: 2026-12-24`, `math: true`, plus the author's `description`. No `mermaid`.

| Section | Carries |
|---|---|
| Introduction | Shannon's question — how much information is in English? Answer it on TinyStories without gradients. |
| The model | Add-k unigram and interpolated backoff, each cited to its equation in Shannon 1948 / Chen & Goodman 1999. The units caveat: their bits per *letter*, ours nats per *word*. |
| The code | `{% include_source femtochat/2026-12-24-the-n-gram-baseline/ngram.py python %}` |
| The numbers | `REPORT.md`'s two tables; `lam` tuned on a *train* holdout, not on val. |
| What it means | Beats the 12,528-parameter toy (2.3416 vs 3.8075), loses to the 1,334,272-parameter one (vs 1.9338). State the V=4000 caveat here — 2.6381 — because it seeds post 3. |
| Closing | The transformer has to earn its parameters; is the toy badly built or badly sized? |

**Out of scope for this plan:** the implementation post's re-date and folder rename, the scaling post's derivation and bits-per-byte script, and any `_posts/` edit. Each is its own plan.

**One accepted staleness.** After Tasks 2 and 3 the implementation folder holds six scripts, and the executed `docs/plans/2026-12-24-coherent-toy-trainer.md` and `docs/specs/2026-12-24-ngram-simple-design.md` still count seven and eight. Both are historical records of finished work, and `docs/specs/2026-12-24-ngram-simple-design.md` names editing them a non-goal — so they are left as written.

**One correction to carry into the design doc:** its Mechanical changes §2 claimed `REPORT.md` would record the packed file's move. The implementation folder's `REPORT.md` never mentions the n-gram, so there was nothing to record — the move is visible in git and Task 4's `REPORT.md` names where it went.
