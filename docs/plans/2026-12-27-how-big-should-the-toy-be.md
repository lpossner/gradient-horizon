# How Big Should the Toy Be? Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure the M1's throughput at twenty model sizes, derive a 1-hour
compute-optimal config from Chinchilla's 20:1 heuristic and the vocabulary
scaling law, then spend the hour twice at V=1000 and V=4000 and compare each
against its prediction.

**Architecture:** Two new scripts in a new post folder measure and derive; the
resulting configs go into the *existing* trainer, not a second one, so the four
published ablation runs stay reproducible. The new figure is a new file beside
the published ones.

**Tech Stack:** Python 3.11 via `femtochat/.venv`, PyTorch on MPS, TensorBoard
events, matplotlib.

**Spec:** `docs/specs/2026-12-27-how-big-should-the-toy-be-design.md`

## Constraints

- **No test suite exists and none is added.** `CLAUDE.md`: "No tests, no CI
  beyond deploy. Verification is running the real command." Each task verifies
  by running the script and checking its output.
- Paths resolve from `__file__`, never `cwd`. `FEMTOCHAT_INPUT_DIR` and
  `FEMTOCHAT_OUTPUT_DIR` override. Interpreter is `femtochat/.venv/bin/python`.
  `ruff check` and `ruff format --check` pass from the repo root. Run everything
  from the repo root.
- **The corpus is read-only.** `input/tinystories-dataset/` (V=1000) and
  `input/v4000/tinystories-dataset/` (V=4000) are both load-bearing for
  published numbers.
- Constants: 20 tokens/param so `C = 120·N²`; `γ = 0.83`, `N_nv^0 = 33e6`,
  `N_v = V·d` not `2Vd`; 42,810,972 train tokens; `CTX_LEN = 128`,
  `BATCH_SIZE = 64` so 8,192 tokens/step; budget 3600 s.
- **No prose.** The author writes the post; nothing is created under `_posts/`.

## Traps

1. **V=4000 without `FEMTOCHAT_INPUT_DIR` overwrites the V=1000 bins.**
   `prepare()` rebuilds `DATA_DIR` whenever `meta.json` disagrees. Task 4.
2. **`ablation.png` silently gains two curves.** `ablation_fig()` iterates every
   entry in `RUNS`. Task 3.
3. **The figure cannot be `loss.png`.** That file is published with the baseline
   curve. Task 5.
4. **`RunConfig` has no step count** and `STEPS` is a module constant. Task 3.
5. **`derive_scaling.py` before a fit exists, or a non-positive `--hours`.**
   Expect a named message, not a traceback. Task 2.

---

### Task 1: `measure_throughput.py`

**Files:** create `femtochat/xxxx-xx-xx-how-big-should-the-toy-be/measure_throughput.py`
and `REPORT.md`.

**Interfaces:** consumes `GPT`, `GPTConfig` from
`2026-12-27-implementation-of-femtochat/model.py` via `sys.path.insert`, as
`2026-12-28-training-of-femtochat/train.py:20-31` does. Produces
`RunShape(emb_dim, n_heads, n_layers)`, `measure() -> list[Point]`,
`fit_power_law(points) -> Fit(c, p, residuals)`, and `throughput.json`
(`{"c", "p", "points"}`). Task 2 reads that file and imports `RunShape`.

- [ ] Write it: twenty `(emb_dim, n_layers)` shapes, `n_heads = emb_dim // 32`,
  `vocab_size` 1000, from ~211K to ~6.5M params. Five untimed warmup steps then
  50 timed, with `torch.mps.synchronize()` around the timed block. Least-squares
  fit of `log(seconds_per_step)` on `log(params)`. Print params, ms/step, GFLOPS,
  relative residual per row, then `c` and `p`. Flags `--steps` (50), `--warmup`
  (5).
- [ ] Run it from the repo root. Expect twenty rows, params rising to ~6.5M,
  GFLOPS rising roughly 20 → 300, residuals under 10%, `throughput.json`
  written, under ten minutes.
- [ ] Put the table, the fit, the residual range and the command in `REPORT.md`.
- [ ] `ruff check` and `ruff format --check`, then commit.

### Task 2: `derive_scaling.py`

**Files:** create `femtochat/xxxx-xx-xx-how-big-should-the-toy-be/derive_scaling.py`,
modify that folder's `REPORT.md`.

**Interfaces:** consumes `throughput.json` and `RunShape` (bare import — the
script's own directory is `sys.path[0]`). Produces
`solve_budget(fit, seconds) -> (n_params, n_tokens)`,
`solve_vocab_params(n_total, n_v0) -> float`,
`pick_shape(n_total, vocab_size) -> RunShape`, and on stdout the two
`RunConfig(...)` lines Task 3 pastes in.

- [ ] Write it. Constants carry provenance in the name:
  `CHINCHILLA_TOKENS_PER_PARAM = 20`, `TAO_GAMMA = 0.83`, `TAO_N_NV_0 = 33e6`,
  `TAO_N_V_0`, `CORPUS_TRAIN_TOKENS = 42_810_972`, `TOKENS_PER_STEP = 8192`.
  `solve_budget` iterates `C = c·N^p·seconds` then `N = sqrt(C/120)` to a fixed
  point. `solve_vocab_params` iterates
  `n_v = TAO_N_V_0 · ((n_total - n_v)/TAO_N_NV_0)^γ`. `pick_shape` searches
  integer `(emb_dim, n_layers)` for the closest `12·L·d² + V·d`, reporting the
  percentage error. `main()` takes `--hours` (1), refuses non-positive, and
  prints `N`, `D`, steps, epochs, `N_v`, `V`, and one `RunConfig(...)` per
  vocabulary, both hitting the same `N`.
- [ ] Resolve `TAO_N_V_0` from the paper's released code; failing that, calibrate
  from its validation point (`N_nv = 2.87e9`, `V_opt = 35_000` at `1.2e21`), say
  which route in a comment, and print `V` at 0.5× and 2× `TAO_N_V_0` so the post
  reports a band.
- [ ] Run `--hours 1`. Expect `N` in the low millions, `D` 40M–60M, epochs
  1.0–1.5, and two configs within 2% on parameter count.
- [ ] Check the refusals: `--hours 0` names the flag; a missing
  `throughput.json` names `measure_throughput.py`. Non-zero exit, no traceback.
- [ ] Check convergence: seed `solve_budget` at 10_000, 1_000_000 and
  100_000_000; all three must agree to within 0.1%.
- [ ] Check `CORPUS_TRAIN_TOKENS` against
  `len(np.memmap('femtochat/input/tinystories-dataset/train.bin', dtype=np.uint16))`
  = 42,810,972.
- [ ] Record in `REPORT.md`, `ruff`, commit.

### Task 3: Add the configs to the existing trainer

**Files:** modify `femtochat/2026-12-28-training-of-femtochat/train.py` and
`make_figures.py`.

**Interfaces:** consumes Task 2's printed lines. Produces `RunConfig` with a
`steps: int` field; `CONFIGS` with the two new labels (`scaling-v1000`,
`scaling-v4000`); `make_figures.RUNS` with the same two so the existing assert
holds; `ABLATION_RUNS` and `SCALING_RUNS` partitioning it.

- [ ] Add `steps` to `RunConfig`; the four existing configs get `steps=10_000`,
  preserving published behaviour exactly. Thread `preset.steps` through
  `train()`'s `range`, both `get_lr` calls and the final `print_loss_line`,
  replacing the module constant.
- [ ] Paste the two new configs, commented as holding `N` and `D` fixed and
  differing in `V` alone, with the input directory differing too.
- [ ] In `make_figures.py` keep `RUNS` complete (so the assert against `CONFIGS`
  still fires) and add `ABLATION_RUNS` / `SCALING_RUNS` plus an assert that they
  partition it. Point `ablation_fig()` at `ABLATION_RUNS`.
- [ ] Check the assert still catches a gap: add a temporary `"orphan"` to `RUNS`,
  import the module, expect an `AssertionError` naming it, then remove it.
- [ ] `train.py --help` lists all six labels. `ruff`, commit.

### Task 4: Run both configs

**Files:** modify the new folder's `REPORT.md`.

- [ ] `shasum -a 256 femtochat/input/tinystories-dataset/*.bin` and record the
  hashes as the "before" state.
- [ ] `train.py --config scaling-v1000`. Expect `Using cached bins` naming
  `input/tinystories-dataset`, then the run. Record actual wall clock.
- [ ] `FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v4000" train.py --config
  scaling-v4000`. The override must be **absolute** — `prepare()` puts the value
  straight into `Path(...)`.
- [ ] Re-run the `shasum`. Identical hashes, or the V=4000 run rebuilt the
  V=1000 bins and the four published runs are no longer reproducible.
- [ ] Record both runs' label, `N`, `D`, `V`, steps, predicted vs actual wall
  clock, and final val/loss against prediction. Commit.

### Task 5: The comparison figure

**Files:** modify `make_figures.py` and the new folder's `REPORT.md`.

- [ ] Add `scaling_fig()` drawing both runs' `val/loss` on one linear axis in
  `SCALING_RUNS` order, labelled by vocabulary, reusing `panel`, `label_ends` and
  `finish`. Write to `output/figures/scaling.png`. **Not `loss.png`** — that file
  is published with the baseline curve. Wire it behind `--scaling`, leaving the
  existing default behaviour untouched.
- [ ] Draw it. Expect two labelled curves with final values annotated.
- [ ] `git status --short assets/img/femtochat/2026-12-28-training-of-femtochat/`
  shows no change to `loss.png` or `ablation.png`.
- [ ] `bash tools/sync_kaggle.sh figures`, commit the script, the PNG and its
  mirror.

### Task 6: Amend the specs

**Files:** modify `docs/specs/2026-12-24-blog-arc-design.md`,
`docs/specs/2026-12-27-how-big-should-the-toy-be-design.md`,
`femtochat/2026-12-28-training-of-femtochat/REPORT.md`.

- [ ] Arc design: fixed-token → fixed-compute; four test runs → two at fixed `N`
  and `D`; post 3's figure lives in the training post's asset directory.
- [ ] New spec: record the figure name, the `TAO_N_V_0` route taken, the measured
  `c` and `p`.
- [ ] The training REPORT's closing sentence says the next post replaces the
  tokenizer with BPE. This post is not that one — flag it for the author rather
  than guessing.
- [ ] Commit.

### Task 7: Hand over

- [ ] `bash tools/test.sh` — production build and htmlproofer pass.
- [ ] Report to the author: the post's structure (spec §"The post"), the figure
  path `/assets/img/femtochat/2026-12-28-training-of-femtochat/scaling.png`, and
  the two open calls — the post's title, and whether the derived config becomes
  the toy's default.

## Notes

- **The spec's table will move.** `N ≈ 2.67M`, `D ≈ 53.5M`, 1.25 epochs come
  from a two-point fit that Task 1 replaces. Task 2's output is the real answer;
  the spec is a ballpark to sanity-check against.
- **One hour is a prediction, not a control.** The runs are step-counted, so
  their wall clock is an outcome. A large miss means the throughput fit is wrong,
  which is the post's most interesting finding, not a failure to retry around.
