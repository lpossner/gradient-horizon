# Vocabulary and capacity ablation for the toy trainer

## Intent

The toy trainer currently sits at **val/loss 3.8075** nats/token with a
1000-word vocabulary and a 12,528-parameter model. The loss should come down,
and — because the post's arc claims the *tokenizer* is what holds this model
back — the drop has to be attributable. Two levers are available and they point
at opposite narratives:

- **Vocabulary.** 7.61% of tokens are `<unk>`. The model is charged for
  uncertainty on every one, and no amount of training can resolve it, because
  the information was discarded before training began.
- **Capacity.** `emb_dim=8` means 8×8 attention and FF matrices. REPORT.md
  already observes the run "converges early and then has nowhere left to go",
  which is what a starved model looks like.

If capacity is the real constraint, the next post's BPE rewrite is aimed at the
wrong thing. This ablation is how we find out.

## Goals

- Lower val/loss on TinyStories with the word-level tokenizer.
- Separate the vocabulary effect from the capacity effect, with the interaction.
- Restore the n-gram baseline at the new vocabulary, so the post keeps its
  external comparator.
- Leave the published trainer legible as a hand-written toy.

## Non-goals

- Replacing the tokenizer with BPE. That is the next post in the arc, and this
  ablation only decides how much of the loss that rewrite can plausibly buy.
- Competing with published TinyStories models. Different tokenization, so the
  numbers are not comparable and we will not pretend otherwise.

## Anti-goals

- A single confounded run presented as evidence for a tokenization claim.
- Quietly turning the toy trainer into a flag-driven framework. The flagless
  trainer is a deliberate decision (commit 7655f47) and part of the post.
- Producing plots that never reach the site. See **Figure paths** below.

## Constraints (measured unless noted)

| Fact | Value |
|---|---|
| Word types in TinyStories (200k stories) | **22,943** |
| Types seen exactly once | 5,551 |
| Train / val tokens | 42,810,972 / 4,534,219 |
| `<unk>` at V=512 / 1000 | 13.32% / 7.61% |
| `<unk>` at V=2000 / 4000 / 12000 | 3.54% / 0.87% / 0.05% |

Step cost on MPS, batch 64 × ctx 128, measured over 30 steps after warmup at
V=2000 by a throwaway benchmark — **not** the same basis as the completed-run
figure beside it, which is wall clock over a real 10,000-step run including
periodic sampling and evaluation:

| config | benchmark ms/step | → 10k steps | completed run |
|---|---|---|---|
| 8/2/4 | 56.9 | 9.5 min | **8 min 7 s** (48.7 ms/step) |
| 128/8/6 | 410.9 | 68.5 min | — |
| 256/8/8 | 922.8 | 153.8 min | — |

REPORT.md currently says TinyStories uses "roughly 1,500" words. That is wrong
by 15× and load-bearing for its argument; it is corrected above.

Other constraints found in the code:

- `prepare()` reuses `input/TinyStories/` whenever the three files exist, and
  the bins are keyed on neither `MAX_STORIES` nor `VOCAB_SIZE`. Changing either
  silently reuses stale ids and the run trains to completion against garbage.
  This is the single most dangerous behaviour in the current trainer.
- `make_figures.py` refuses a `tensorboard/` directory holding more than one
  run, because it would merge them into one curve that runs backwards.
- `.gitignore:63-65` ignores `femtochat/**/output/*` and un-ignores only
  `output/figures/` and `output/figures/*.png`. `tools/sync_kaggle.sh:311`
  globs exactly `femtochat/*/output/figures`, and the deploy workflow's
  allowlist re-includes only `femtochat/**/output/figures/**`. A figure written
  anywhere else is ignored, never synced, and never deploys.
- `ngram.py` defaults `vocab_size=512` and `main()` never passes the real value,
  so `ravel_multi_index` raises `ValueError: invalid entry in coordinates array`
  on any token id ≥ 512. It cannot currently run at all against the V=1000 bins.
- `ngram.py`'s `MAX_ORDER = 6` is coupled to V through int64 packing: the
  packed key is Vⁿ and must fit in int64, so the largest legal order is
  `floor(63 / log2(V))` — order 6 up to V=1448, order 5 up to V=6208, order 4 up
  to V=55108. Order 6 is therefore **legal at today's V=1000**; it only has to
  drop to 5 at V=4000. What is broken today is the `vocab_size` default alone.

## The four runs

| Label | V | dim / heads / layers | params | cost |
|---|---|---|---|---|
| `baseline` | 1000 | 8 / 2 / 4 | 12,528 | **already have it** — val 3.8075 |
| `vocab` | 4000 | 8 / 2 / 4 | 36,528 | ~10 min |
| `params` | 1000 | 128 / 8 / 6 | 1,334,272 | ~69 min |
| `both` | 4000 | 128 / 8 / 6 | 1,718,272 | ~69 min |

New compute ≈ 2.5 h. `baseline` is the existing run, kept as the reference.

Parameter counts are `model.parameters()`, which dedupes the weight-tied
embedding (`model.py:176`). Summing `state_dict()` instead double-counts that
matrix and inflates `both` to 2.2M — do not report that number.

V=4000 is the pick because it takes `<unk>` from 7.61% to 0.87% — nearly all of
the permanent tax — while leaving the embedding table at 512k of 1,718,272
parameters (29.8%). V=12000 would all but eliminate `<unk>`, but the embedding
would then dominate the network, which is the wrong place to spend parameters at
this size. `ctx_len` stays 128: with word-level tokens that window is already a
whole TinyStories story.

## Approaches

**A. `--config` presets in `train.py`, driven by a `sweep.py` runner.** One new
flag selects among four named presets; every other setting stays a module
constant exactly as today. The runner mirrors the pattern already used by
`xxxx-xx-xx-pretraining-ablations-of-femtochat/sweep.py` (subprocess over
`train.py`, one run per config). **Chosen.**

**B. A full flag set like the ablations post's `train.py`.** Rejected: reverses
7655f47 wholesale and produces a trainer that reads as a framework rather than
the hand-written toy the post is about.

**C. Hand-edit the constants between runs, no code change.** Rejected: four
runs means four manual edits, and a stale edit produces a mislabelled result
that nothing catches. The whole reason to write a runner is that this is exactly
the error it prevents.

## Design

**Config selection.** `train.py` gains a `CONFIGS` dict mapping each label to
its `(vocab_size, emb_dim, n_heads, n_layers)`, read by a single new `--config`
flag that defaults to `baseline`. The constants at the top of the file keep
their current role for everything else — steps, batch size, LR, seed, prompt —
so REPORT.md's "every setting for this run is a constant" line survives with one
documented exception. `--config` is parsed before `prepare()`, which reads
`VOCAB_SIZE`. `build_model` currently takes only `vocab_size` and reads the
geometry from module globals, so it takes the whole preset instead.

**Figure paths — this is the part that silently fails if got wrong.** Every
figure stays at `<post>/output/figures/*.png`; that is the only path git tracks
and the only path the sync script and the deploy allowlist look at. Runs are
separated by a label subdirectory *under* `output/tensorboard/`, following
`xxxx-xx-xx-pretraining-ablations-of-femtochat/make_figures.py`, which keeps
`TB = OUTPUT_DIR/"tensorboard"` and maps label → `TB/<subdir>`:

- `output/tensorboard/<label>/` — one run's event files, so the
  one-run-per-directory rule holds and `make_figures.py`'s existing guard keeps
  working unchanged
- `output/figures/loss.png` — the single-run curve for `both`, since that is the
  run the payoff paragraph describes. This keeps its current name so the post
  and `assets/` reference need no change.
- `output/figures/ablation.png` — the four val/loss curves on one axis, new
- `output/<label>.pt` — one checkpoint per run, so four runs coexist

An earlier draft of this design put runs at `output/runs/<label>/`. That is
wrong: figures there would be gitignored, unsynced, and undeployed.

**Per-run corpus.** V=1000 and V=4000 cannot share bins. `FEMTOCHAT_INPUT_DIR`
sets `INPUT_DIR`, and `DATA_DIR = INPUT_DIR / "TinyStories"` (`train.py:43,45`),
so the override names the *parent* of `TinyStories`, not `TinyStories` itself:

- V=1000 → `femtochat/input` → `femtochat/input/TinyStories`
- V=4000 → `femtochat/input/v4000` → `femtochat/input/v4000/TinyStories`

The runner must pass **absolute** paths. `train.py` feeds the env value straight
into `Path(...)` with no resolution, so a relative value resolves against the
caller's cwd, contradicting CLAUDE.md ("Every script resolves `input/` and
`output/` from its own location"). Getting this wrong writes the V=4000 rebuild
on top of the V=1000 bins, and `prepare()` then reuses them forever.

**Stale-bin guard.** `prepare()` writes a `meta.json` beside the bins recording
`{"max_stories": ..., "vocab_size": ...}` and refuses to reuse a cache whose
`vocab_size` disagrees with the config it was asked for, rebuilding instead. An
older revision of this trainer wrote exactly that file; it was dropped when the
constants were frozen. Restoring it retires the silent-stale-bins failure mode
permanently rather than relying on the runner to clear directories correctly.

**`ngram.py` repair.** `vocab_size` is read from the `vocab.json` beside the
bins rather than defaulting to 512, threaded through *both* construction sites —
the default argument and the two `NGramTable(...)` calls in `tune_lambda` and
`main`, which currently pass no size at all. `MAX_ORDER` becomes derived from V
by the int64 rule above, with an assertion that the requested order fits. The
sweep is then re-run at V=4000 and compared against `both`, since the post's
claim is about the best transformer it ships, not about a deliberately
handicapped one. If the n-gram no longer wins, that is a finding for the post,
not a bug to hide.

**Settling the question.** The 2×2 gives three quantities: Δ from `vocab` alone
(vocabulary's contribution at fixed capacity), Δ from `params` alone
(capacity's contribution at fixed vocabulary), and the interaction. The claim
"the tokenizer is the bottleneck" survives only if `vocab` alone accounts for
more of the drop from 3.8075 than `params` alone does. As a concrete reading, if
capacity buys several times what vocabulary buys, the arc's next post is aimed
at the wrong lever and the design should say so out loud.

## Decisions taken by the user

- Model size: **128 / 8 / 6** (mid), over 64/4/4 and 256/8/8.
- Attribution: **all three** runs, not one combined run.
- `REPORT.md` is **held**. This task produces code and figures; the run record is
  rewritten once all four runs exist rather than twice, and its prose is the
  author's.
- The superseded 512-vocabulary event files are **dropped**.

## Calls I have made

- `--config` presets over a full flag set, to keep the largest possible part of
  the flagless decision intact.
- V=4000 over 2000 and 12000.
- `ctx_len` unchanged at 128.
- Layout by label subdirectory under `output/tensorboard/`, per the existing
  precedent, so figures land where git and the deploy workflow expect them.
- Restoring the `meta.json` stale-bin guard.
- `baseline` is reused from the existing run rather than re-run; same seed, same
  config, and its events move to `output/tensorboard/baseline/`.
- Correcting REPORT.md's "roughly 1,500 words" to 22,943.
- Treating the `ngram.py` repair as in scope rather than deferred: without it
  the ablation has no external comparator and the post's headline claim is
  unverifiable.

## Left to the builder

- Whether `sweep.py` prepares both corpora itself or expects them prepared.
- Whether `output/<label>.pt` is the right checkpoint naming, or the ablations
  post's convention should be followed instead.
- Exact layout of the four-curve ablation figure.
