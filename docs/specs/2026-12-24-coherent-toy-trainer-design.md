# Making the toy trainer coherent

Date: 2026-12-24
Status: approved 2026-12-24
Relates to: `docs/specs/2026-12-22-toy-trainer-simplification-design.md`,
`docs/plans/2026-12-22-vocab-and-capacity-ablation.md`

## Intent

The seven scripts in `femtochat/2026-12-06-implementation-of-femtochat/` were
written and revised at different times and it shows: each has its own shape for
"parse arguments, then do the thing". A reader moving between them has to
re-learn the outline every time — and these are files the post is meant to
inline, so a reader meets several of them in a row.

This is a structural pass only. It gives the folder one outline, removes the
duplication between the trainer and the baseline, and changes no behaviour: the
payoff run's numbers and the published figures must come out identical.

## Goals

- One outline across the scripts: constants, helpers, `main()`, guard.
- The n-gram baseline and the trainer stop carrying two copies of the same paths
  and the same `load_tokens`.
- A run config that reads as what it is, rather than `preset[0]`.
- Which modules get a `main()` is stated once, as a rule, and holds everywhere.

## Non-goals

- Changing the model, the tokenizer, the training math, or the logged numbers.
- Changing what `ngram.py` reads or how it scores; its cross-entropy stays
  directly comparable to `train.py`'s `val/loss`.
- Removing `--config`. `sweep.py` spawns each run with it, so it is load-bearing.
- Touching `tokenizer.py`, `model.py` or `sample.py` beyond their `__main__`
  blocks.

## Anti-goals

- **Growing `train.py` without cause.** Both earlier specs treat it as post
  content to be inlined with `{% include_source %}` and set the anti-goal that it
  fits on a page. The post is still front-matter only, so nothing inlines it
  today and that budget is prospective rather than enforced — but no part of this
  refactor should grow the file without earning its lines back.
- **Changing a published artifact.** `output/figures/loss.png`,
  `output/figures/ablation.png` and `REPORT.md`'s recorded numbers must all
  still be reproducible from the refactored code.
- **A silent behaviour change.** The refactor is verified by comparing parsed
  source trees, not by reading the diff.

## Constraints

- Python 3.11, ruff 0.16 with no config beyond the `known-first-party` list
  added to `femtochat/pyproject.toml`, so `ruff check` and `ruff format` must
  pass from any working directory.
- `sweep.py` reads `train.CONFIGS`; `make_figures.py` reads `train.CONFIGS` and
  asserts its own `RUNS` matches. Both couplings already exist.
- Scripts resolve `input/` and `output/` from their own location, and
  `FEMTOCHAT_INPUT_DIR` / `FEMTOCHAT_OUTPUT_DIR` override them (CLAUDE.md).

## Approaches

**A — Surface only.** Give every script the same outline, leave each file's
paths and `load_tokens` where they are. Smallest diff, zero new coupling, but
leaves the duplication that makes `ngram.py`'s docstring claim "the same file
train.py reads" while its return type disagrees with train.py's.

**B — Extract a shared module.** A fourth file holding the paths, `load_tokens`
and the run config; every script imports it. Cleanest duplication-wise, but it
adds a module to a folder whose whole point is being readable end to end, and
splits the constants away from the trainer that uses them.

**C — Cross-import.** `ngram.py` imports `DATA_DIR` and `load_tokens` from
`train.py`, as `sweep.py` and `make_figures.py` already import `CONFIGS`. No new
file, one fewer copy, and the "same file train.py reads" claim becomes literal
rather than a comment.

**Chosen: C.** B is better engineering and worse for this folder; A leaves the
duplication that started the question. C's cost is recorded under Consequences.

## Design

### The outline

Every script that parses arguments — `train.py`, `ngram.py`, `sweep.py`,
`make_figures.py` — has this shape:

```python
"""One line naming what this script does."""

imports...

constants...

helpers...

def main() -> None:
    parser = argparse.ArgumentParser(description="...")
    parser.add_argument(...)
    args = parser.parse_args()
    ...


if __name__ == "__main__":
    main()
```

The parser is built *inside* `main()`. `train.py`'s separate `build_parser()`
and `parse_args()` are deleted; `sweep.py`'s `parse_args()` is deleted and
inlined. The guard is always exactly two lines.

`tokenizer.py`, `model.py` and `sample.py` take no arguments; their `__main__`
block stays a demonstration rather than a `main()`. The rule is therefore: a
script with a CLI gets `main()`, a module whose block is a demonstration keeps it
in the guard. Wrapping a demonstration in a function would add two lines each to
`model.py` and `tokenizer.py` as post content without changing what runs.

### `train.py`

- Delete `build_parser()` and `parse_args()`; the parser moves into a new
  `main()`, which does what the guard does today: read `--config`, look up
  `CONFIGS`, call `prepare(preset)`, call `train(preset, label)`.
- `CONFIGS`' bare 4-tuple becomes a `NamedTuple`, so `preset[0]` reads
  `preset.vocab_size` and the "order is (vocab_size, emb_dim, n_heads, n_layers)"
  comment stops being the only statement of the field order:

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

  Keyword arguments, so the entries no longer depend on positional order either.
  Each fits on one line at 78 characters; `cast` becomes `NamedTuple, cast` in
  the `typing` import.

- `load_tokens` keeps its definition here, since `ngram.py` will import it. Its
  annotation becomes `np.memmap`, which is what it returns, rather than
  `np.ndarray`.
- **Line count.** The `build_parser` / `parse_args` / guard swap is neutral —
  about 16 lines out, 16 in. The `NamedTuple` is *additive*: a 5-line class
  replaces the one comment line that names the fields, so the file grows by
  roughly 4–6 lines. That is its entire cost, and it is accepted.
- **Every site moves with it**: `CONFIGS`' annotation, and the
  `preset` parameters of `prepare`, `build_model` and `train`. `build_model`
  also stops unpacking — it reads `preset.emb_dim`, `preset.n_heads` and so on
  — which removes the one place a wrong field order could swap two values
  silently. Leaving the three `tuple[int, int, int, int]` signatures behind
  would make the change half-done.

### `ngram.py`

- Delete `SCRIPT_DIR`, `INPUT_DIR`, `DATA_DIR` and `load_tokens`; import
  `DATA_DIR` and `load_tokens` from `train`. `vocab_size_from_bins()` keeps its
  body and reads the imported `DATA_DIR`.
- `os` and `Path` become unused and are dropped from the imports.
- `main()` and the parser are already the target shape; unchanged apart from
  the removals.

### `sweep.py`

- `parse_args()` is inlined into `main()`.
- `config_vocab_sizes()` reads `preset.vocab_size` instead of `preset[0]`.
- Nothing else: the root checks, the refusal messages and the spawn logic are
  behaviour that is already correct and deliberately verbose.

### `make_figures.py`

- `print(f"figures written to {FIGURES_DIR}")` moves from the `__main__` guard
  into `main()`. This one is not a behaviour change: importing the module never
  printed, and running it as a script printed the same line before and after. It
  is for the outline — the guard is exactly one call in every script — and so
  that `main()` reports its own result rather than leaving its last line to the
  caller.
- The parser is already inline in `main()`; unchanged.

## Consequences

- **`ngram.py` gains `train.py`'s import graph.** Importing `train` pulls in
  `torch` and `datasets` and evaluates the module-level `DEVICE` probe, so the
  baseline stops being a numpy-only script and pays a few seconds of import cost
  on `--sweep`. Accepted: a sweep runs for minutes, and `sweep.py` and
  `make_figures.py` already import `train`. If it ever matters, B is the fix.
- **`CONFIGS`' element type changes, and nothing breaks.** A `NamedTuple` is
  still a tuple, so `preset[0]`, the four-way unpack in `build_model`, and the
  six readers of `CONFIGS` all keep working: `choices=list(CONFIGS)` and
  `CONFIGS[args.config]` in `train.py` and `set(CONFIGS)` in `make_figures.py`
  only touch keys. The `preset[0]` → `preset.vocab_size` edits are readability,
  not repair.
- The published figures and `REPORT.md`'s numbers are unaffected, because no
  arithmetic, no constant value and no tensor operation changes.

## Verification

The refactor is behaviour-preserving, so the checks are that it is. Nothing here
is a judgement call about whether the diff "looks right".

**1. Source-tree comparison, against an explicit delta list.** Parse each file
before and after, strip docstrings and all annotations (parameter, return and
`AnnAssign`), then diff the trees. An unrestricted "must be identical" is wrong,
because this refactor adds, removes and moves things by design; an unrestricted
"diff and eyeball" catches nothing. The rule is: the *only* differences are the
ones enumerated here, and a script asserts the diff is exactly this set.

| File | Permitted differences |
|---|---|
| `train.py` | `build_parser`, `parse_args` removed; `main` added; `RunConfig` added; `CONFIGS` values become `RunConfig(...)` calls; import block changed |
| `ngram.py` | module-level `SCRIPT_DIR`, `INPUT_DIR`, `DATA_DIR`, `load_tokens` removed; import block changed |
| `sweep.py` | `parse_args` removed; `main` changed; `config_vocab_sizes` reads `preset.vocab_size` |
| `make_figures.py` | `main` gains one `Expr` statement |
| `tokenizer.py`, `model.py`, `sample.py` | none — identical |

**2. Strip annotations, but pin the config separately.** Stripping annotations
is what erases the `NamedTuple`'s field *names*, which is the entire content of
the one new structure — so a wrong field order would slip through, and the
end-to-end run would not catch it (only `model.py`'s `dim_out % num_heads == 0`
assert would, and only by luck). So pin the config directly:

```python
assert CONFIGS["baseline"] == (1_000, 8, 2, 4)
assert CONFIGS["vocab"] == (4_000, 8, 2, 4)
assert CONFIGS["params"] == (1_000, 128, 8, 6)
assert CONFIGS["both"] == (4_000, 128, 8, 6)
```

A `NamedTuple` compares equal to the plain tuple, so this asserts the field
order the `RunConfig` class declares, not merely the values it is handed.

**3. The baseline's numbers.** `ngram.py --order 4 --sweep --max-tokens 40000`
must print `5.0869 / 3.2204 / 2.5822 / 2.3416` — captured from the current code
before any edit, so this is a comparison against a real prior run rather than a
number copied from a document.

**4. The published figures.** `FIGURES_DIR` derives from `FEMTOCHAT_OUTPUT_DIR`,
so pointing that at a copy writes the plots into the copy and proves nothing
about the committed artifact. Instead: hash the decoded pixel arrays of the two
committed PNGs, run `make_figures.py` with the **real** output directory, hash
again, and restore the original files if the hashes differ. Decoded pixels rather
than raw bytes, since PNG carries encoder metadata that has nothing to do with
the plot. This is the byte-for-byte check the ablation plan's Task 3 used.

**5. `train.py` end to end.** A scratch copy with `STEPS` cut to a handful,
`FEMTOCHAT_OUTPUT_DIR` pointed at a temp directory, so the payoff run's
`output/tensorboard/baseline/` is never appended to. This exercises `prepare()`'s
cache branch, the loop, `log_step`, `sample_now` and the checkpoint write. It
does not verify the numbers — the tree comparison and the config assertion do
that.

**6. The mechanical checks.** `sweep.py --dry-run` and `train.py --help` each
compared to output captured before the change, not to a remembered shape: the
dry run prints three runs plus a skip line for `baseline`, and a hardcoded "four"
would be a false failure. `ruff check` and `ruff format --check` pass from both
the repo root and the post folder, since the whole reason the config exists is
that those two disagreed.

## Left to the builder

Nothing. This section's two questions — whether to keep `RunConfig`, and whether
the three library modules also get a `main()` — were settled during review and
are recorded above. What remains is mechanical: apply the deltas, run the
verification, and report rather than interpret if a check fails.
