# The blog arc: from a count table to a scaled toy

Date: 2026-12-24
Status: approved 2026-12-24. Post 1 is being planned now; posts 2–4 await their
own plans, and the author writes every post.
Relates to: `docs/roadmap.md` (Phase 0's "publish each milestone"),
`docs/specs/2026-12-24-ngram-simple-design.md`,
`docs/specs/2026-12-22-vocab-and-capacity-ablation-design.md`,
`docs/specs/2026-12-24-coherent-toy-trainer-design.md`

## Intent

Four posts, in reading order, from the code that exists today:

1. **The n-gram baseline** — a count table, no training, as the reference every
   later number is read against.
2. **Implementation of Femtochat** — the hand-written toy GPT, its payoff run,
   and the fact that it loses to the count table.
3. **Scale the first iteration of Femtochat** — Chinchilla and the vocabulary scaling law
   derive the next configs on paper, four runs test the derivations, and the two
   laws turn out to disagree about the embedding table.
4. **RoPE and overtraining** — named here, designed later.

The arc's spine is that each post ends on a question the next one answers: the
n-gram post asks what the transformer is for; the implementation post asks why it
lost; the scaling post asks how much of the loss was the size.

**Why this shape.** The 2026-12-22 ablation design set out to show that the
tokenizer was the bottleneck. The runs say the opposite — vocabulary alone made
the loss *worse* (3.8075 → 4.1814) while capacity alone bought 1.87 nats — and
the n-gram sweep says why: the unit moves with the vocabulary (a 4-gram goes
2.3416 → 2.6381 as V goes 1000 → 4000, with no training involved). Presenting the
ablation as evidence for the original claim would be presenting a confounded
number as a finding. The arc is what lets the honest result be the story.

## Goals

- Four posts that can each be read alone, and that gain from being read in order.
- Every number in every post reproducible from a committed command.
- The published code lives in the folder of the post that discusses it.
- The n-gram post is **small**: no new runs, no new figures, one table.

## Non-goals

- Writing the prose. The author writes the posts; this document plans their
  structure and the code and figures they cite.
- A fifth post. Bits per byte is a section of post 3, not a post of its own.
- Any new training run. Every number below already exists in `output/logs/`,
  `output/tensorboard/` or `REPORT.md`.
- Post 4 beyond naming it.

## Anti-goals

- **A post whose headline number is confounded.** Post 3 must not compare
  `nats/token` across vocabularies in a sentence that reads as a modelling result.
- **Two implementations of one model in two posts' folders.** The repo's
  anti-goal about divergent copies applies to `ngram.py` as much as to the
  trainer.
- **An empty published post.** See Constraints — this is a live defect, not a
  hypothetical.

## Constraints

**Permalinks.** `/posts/:title/`, derived from the filename. Renaming a post file
changes its public URL. Nothing in `_posts/`, `_drafts/` or `_tabs/` links to
`2026-12-06-implementation-of-femtochat`, so re-dating it breaks no internal link.

**The empty post is live.** `_posts/2026-12-06-implementation-of-femtochat.md` has
front matter and no body, is committed (`e0240de`), and is on `origin/main`. Its
date is in the past, so the site publishes an empty page today. Jekyll's default
is `future: false` and `_config.yml` does not override it, so a future date hides
a post — which is the fix, and the rule this arc adopts: **no post carries a date
in the past until its body exists.**

**Figure paths.** The chain is fixed: `train.py` → `output/tensorboard/<label>/`
→ `make_figures.py` → `<post>/output/figures/*.png` → `assets/img/femtochat/<post
folder name>/` → the post's `/assets/img/femtochat/<post folder name>/<file>.png`.
`tools/sync_kaggle.sh figures` mirrors `femtochat/*/output/figures` into
`assets/img/femtochat/<same folder name>/`, so a folder rename needs the asset
directory renamed with it, and the old directory deleted or it lingers as a
stale copy. The deploy workflow's allowlist re-includes only
`femtochat/**/output/figures/**`.

**Folder per post.** `femtochat/<post filename without extension>/`. A post that
needs no code and no new figures needs no folder.

**Inlining.** `_plugins/include_source.rb` provides
`{% include_source <repo-relative path> <lang> %}`. It reads the file at build
time, so an inlined block cannot drift from the code.

**No tests, no CI beyond deploy.** Verification is running the real command.

**Reproduction.** The n-gram numbers in this arc, at both vocabularies:

| order | V=1000 | V=4000 |
|---|---|---|
| 1 | 5.0869 | 5.5626 |
| 2 | 3.2204 | 3.5213 |
| 3 | 2.5822 | 2.8457 |
| 4 | 2.3416 | 2.6381 |

Run as
`femtochat/.venv/bin/python femtochat/<fold>/ngram.py --order 4 --sweep --max-tokens 40000`,
with `FEMTOCHAT_INPUT_DIR` at `$PWD/femtochat/input` and `$PWD/femtochat/input/v4000`
respectively — absolute, per the 2026-12-22 spec, because the env value reaches
`Path(...)` unresolved. The full path matters: once post 1's folder holds its own
`ngram.py`, a bare `ngram.py` in a reproduction command is ambiguous.

**These eight numbers are recorded nowhere in the repo.** They were printed to a
terminal; `output/logs/` holds no sweep output and is gitignored. Post 1's
headline table therefore has no committed provenance, and finding them a home is
part of the work — see **Open calls**.

The four run losses are in `output/logs/sweep-*.log` and
`output/logs/train-vocab1000.log`, both gitignored, and in `REPORT.md`, which is
tracked and which the posts cite:

| label | V | dim/h/l | params | val/loss |
|---|---|---|---|---|
| `baseline` | 1000 | 8/2/4 | 12,528 | 3.8075 |
| `vocab` | 4000 | 8/2/4 | 36,528 | 4.1814 |
| `params` | 1000 | 128/8/6 | 1,334,272 | 1.9338 |
| `both` | 4000 | 128/8/6 | 1,718,272 | 2.0918 |

## Approaches

The choice of arc shape is recorded in the conversation: prediction-first
(derive the configs from the laws, then test them) over a diagnosis-first post
that leads with the anomaly, and over a single merged implementation-plus-
ablation post. Two posts over one is what keeps the implementation post shippable
without the scaling work finished.

The n-gram file's home was decided the same way: the n-gram post gets its own
folder and the file carries its own paths, rather than staying in the
implementation folder and importing from `train.py`. The cost is that the
`ngram_simple.py` refactor's `from train import DATA_DIR, load_tokens` is undone
and about fifteen lines of path and `load_tokens` are duplicated in the new
folder. Accepted: the alternative is a post whose subject lives in another post's
folder.

## Design

### Dates and files

Post 2 is re-dated because it must follow post 1 and because a past date on an
empty body publishes an empty page. Post 3's date is set on the day it is
finished.

| # | Post | File | Folder |
|---|---|---|---|
| 1 | The n-gram baseline | `_posts/2026-12-24-the-n-gram-baseline.md` | `femtochat/2026-12-24-the-n-gram-baseline/` |
| 2 | Implementation of Femtochat | `_posts/2026-12-27-implementation-of-femtochat.md` | `femtochat/2026-12-27-implementation-of-femtochat/` |
| 3 | Scale the first iteration of Femtochat | `_posts/2027-01-03-scale-the-first-iteration-of-femtochat.md` | `femtochat/2027-01-03-scale-the-first-iteration-of-femtochat/` |
| 4 | RoPE and overtraining | not yet | not yet |

The four are not the whole series. `_posts/2026-12-23-tinystories.md`, "The
TinyStories corpus", published 2026-12-24 in `femtochat/2026-12-23-tinystories/`,
sits before post 1 and introduces the corpus and the word-level tokenizer. It was
added after this design was approved, so post 2's §2 links to `tokenizer.py` there
rather than inlining it.

### Post 1 — The n-gram baseline

Small. No new runs, no new figures, one table, one inlined file.

**Based on two papers, and no more** — one that introduces the n-gram model, one
that introduces its smoothing. They are the post's spine, not a reading list at
the end: each formula in the code is named to the equation it comes from.

- **Shannon, *A Mathematical Theory of Communication*** (Bell System Technical
  Journal 27, 1948, [DOI][shannon]) — the origin: English text as a succession of
  n-gram approximations, and entropy in bits per symbol. His letter-level
  estimates fall 4.14 → 3.56 → 3.30 bits/letter for orders 1 → 3, which is the
  shape this post reproduces at word level.
- **Chen & Goodman, *An empirical study of smoothing techniques for language
  modeling*** (Computer Speech & Language 13(4):359–394, 1999,
  [DOI][chen-goodman]; the 1996 ACL version is [arXiv:cmp-lg/9606011][chen-arxiv])
  — additive ("add-δ") smoothing at equation (2), which is the unigram
  denominator the code writes; and Jelinek–Mercer interpolation, whose *held-out*
  variant is exactly `tune_lambda`. It also reports that additive smoothing
  performs poorly overall, which the post should concede rather than ignore: the
  code uses it at the unigram level only, which is where it does least harm and
  is the simplest thing that never returns zero.

1. **Introduction.** Shannon's question: how much information is in English? The
   post answers it on TinyStories, without gradients, and the number it produces
   is the yardstick the transformer has to beat.
2. **The model.** Stated as equations before code, cited to the equations above:
   unigram add-k $p_1(w) = (c(w) + k)/(N + kV)$; for $n = 2..\text{order}$ the
   interpolated backoff $p_n(w \mid h) = \lambda\,c(hw)/c(h) + (1 - \lambda)p_{n-1}(w \mid h')$.
   Why only the unigram is smoothed; why an unseen history still loses
   $(1 - \lambda)$ of its weight rather than dropping out; why $\lambda = 1$ above
   order 1 is refused. **Units caveat stated here, not buried:** Shannon's numbers
   are bits per *letter* over a 27-symbol alphabet; ours are nats per *word*
   token, so the two tables can be compared in shape and never in value.
3. **The code.** `{% include_source femtochat/2026-12-24-the-n-gram-baseline/ngram.py python %}`
   — the readable file, whose whole reason to exist is being read. 179 lines is
   long for one block; if the post reads heavy, the alternative is to inline it
   in two places split at the class boundary, or to quote the scoring core and
   link the file.
4. **The numbers.** The V=1000 sweep table (already computed), against Shannon's
   falling-then-flattening curve. `lam` is tuned on a held-out slice of *train*,
   not on val — the held-out interpolation of Chen & Goodman, and the post should
   say so, since tuning on val is the mistake a reader is most likely to have
   made.
5. **What it means for the transformer.** It beats the 12,528-parameter toy
   (2.3416 against 3.8075) and loses to the 1,334,272-parameter one (against
   1.9338) — the count table's number does not move with model size, so it pins
   where a model stops being worse than counting. Also state the vocabulary
   caveat here, first: the 4-gram is 2.6381 at V=4000, and *that* comparison is
   the seed of post 3.
6. **Closing.** The transformer has to earn its parameters. What the arc asks
   next: is the toy losing because it is badly built or badly sized?

### Post 2 — Implementation of Femtochat

The payoff run and an honest reckoning. Reuses `REPORT.md`'s numbers verbatim.

1. **Introduction.** The architecture post described the model; this one trains
   it. Smallest real instance of the same architecture, so every line can be read.
2. **The tokenizer.** A 1000-word vocabulary, `<unk>` as its one special, from
   the 22,943 word types of TinyStories. Links to `tokenizer.py`, which the
   TinyStories post inlines.
3. **The model.** Inlines `model.py` — the same classical GPT-2 for reading that
   the roadmaps sanction as a post artifact rather than the trained checkpoint.
4. **The training loop.** Constants at the top, the bins cache, the memmap, the
   loop, periodic sampling. Inlines `train.py`.
5. **The run.** `REPORT.md`'s table (vocabulary, tokens, steps, final losses,
   wall clock, epochs) and `loss.png`. Loss starts at 6.9046, essentially
   $\ln 1000 = 6.9078$ — the uniform-distribution value, which is the single
   most legible number in the run and should lead the section.
6. **Samples.** The three shown samples (after step 0, 2000, 8000) and the
   `<unk>` count wandering 0 → 18 → 13 → 16 → 10.
7. **`<unk>` is the expected result.** 7.61% of train tokens, second most
   frequent behind `.` at 8.16%; the vocabulary spends its budget on the ~999 most
   common words. This section is `REPORT.md`'s, condensed.
8. **It loses to a count table, and it is 3,417 tokens per parameter.** The
   convergence to a plateau after ~1000 steps, read as what a starved model looks
   like; Chinchilla's 20:1 ratio named as the yardstick that the next post takes
   seriously. Closes by naming RoPE and overtraining as candidates — the
   architecture post already promised modern variants later.
9. **Figures.** `loss.png` alone. `ablation.png` moves to post 3, where the four
   runs are the subject.

### Post 3 — Scale the first iteration of Femtochat

Prediction-first, and the arc's payoff.

> **Amended 2026-12-27, and this section no longer describes what ships.** The
> post fixes a **compute budget** rather than the token count, so it derives $N$
> and $D$ together instead of sweeping configs against a fixed $D$. It uses
> Chinchilla's 20-tokens-per-parameter heuristic alone rather than the band, and
> it replaces the four configs with two runs that hold the architecture fixed and
> vary the vocabulary. It also measures the machine first, because FLOPs are not
> wall clock. The authoritative document is
> `docs/specs/2026-12-27-scale-the-first-iteration-of-femtochat-design.md`.
>
> Its figure lives in `2026-12-28-training-of-femtochat`'s asset directory,
> because the runs' code and events are there. The arc's own rule allows a post to
> reference another post's figures.

1. **Introduction.** Two laws, one corpus, and a question with a number for an
   answer: was the toy small because the architecture is wrong, or because it is
   starved?
2. **Chinchilla.** $\hat{L}(N, D) = E + A/N^{\alpha} + B/D^{\beta}$ under
   $C \approx 6ND$; the frontier exponents ($a \approx 0.5$, $b \approx 0.5$ under
   Approach 1/2; $0.46/0.54$ under Approach 3); the 20:1 rule and Epoch AI's
   refit to ~20–25:1 as the caveat that the paper's own Approach 3 coefficients
   imply ~70:1. Applied to $D = 42{,}810{,}972$: $N_{opt}$ in the 0.6M–2.1M band,
   against the toy's 12,528 and 3,417 tokens/param.
3. **The vocabulary scaling law.** *Scaling Laws with Vocabulary: Larger Models
   Deserve Larger Vocabularies* (Tao, Liu, Dou, Muennighoff, Wan, Luo, Lin and
   Wong, [arXiv:2407.13623][vocab-law], NeurIPS 2024). The $N_{nv}$ /
   $N_v = Vd$ split — $Vd$, explicitly **not** $2Vd$, which matters because
   femtochat ties its embedding. Approach 2:
   $N_v^{opt} = N_v^0 (N_{nv}/N_{nv}^0)^{\gamma}$ with $\gamma = 0.83$ fitted
   (Approach 1 agrees at $0.42/0.50 = 0.84$), $N_v^0$ read off a 33M reference
   model. Approach 3: $\mathcal{L}_u = -E + A_1/N_{nv}^{\alpha_1} +
   A_2/N_v^{\alpha_2} + B/D^{\beta}$ with $D = H f(V)$, $H$ in characters, and
   $A_1 = 1.831$, $A_2 = 0.196$, $B = 2.124$, $E = 5.533$,
   $\alpha_1 = \beta = 0.447$, $\alpha_2 = 0.671$. Compression ratio
   $f(V) = a\log^2 V + b\log V + c$ with $a = 0.0064$, $b = -0.1581$,
   $c = 1.2047$.

   **Both laws are extrapolations here, and §3 should say so out loud.** Their
   main fit spans $N_{nv}$ 33M–1.13B (33M–3B overall, up to 500B characters) and
   varies $V$ only over 4K–96K; the compression fit spans $V$ 1K–1024K; the
   extended check at $N_{nv} = 33$M spans 0.5K–512K. The `params` config's
   $N_{nv} = 1{,}206{,}272$ is ~27× below their smallest fitted model, and
   $V = 1000$–$4000$ sits at and below the lower edge of the main fit's
   vocabulary band. Their assumed embedding dimension for the $N_{nv} \le 50$M
   bucket is 512; ours is 128.

   **Use Approach 2's optimum, not Approach 3's absolute value.** Evaluating
   Approach 3's expression at our $N_{nv}$, $N_v$ and $D$ returns about $-5.53$:
   $-E$ dominates once the model is this small, so whatever unit that fit is in,
   it is not nats per token on TinyStories. The constant drops out of
   $\partial/\partial V = 0$, which is what the derivation script should solve.
4. **The predictions.** A table of numbered, falsifiable predictions with the
   numbers from §2 and §3 filled in, before any run is shown. Each is phrased so
   it can lose.
5. **The control.** The n-gram at both vocabularies, 2.3416 → 2.6381, proving the
   unit moves with V *before* training is involved. This is the section that makes
   §6 readable.
6. **The four runs.** The table and `ablation.png`.
7. **Verdicts.** Capacity alone: unconfounded, −1.87 nats at fixed vocabulary.
   Vocabulary alone: worse, and mostly the metric, with the n-gram as the
   evidence. Both: worse than `params` alone.
8. **The laws disagree, and about exactly one thing.** Chinchilla counts $Vd$ as
   ordinary parameters, making `both` (24.9:1) the config nearest its optimum; the
   vocabulary law splits $N$ and calls V=4000 oversized. Is the embedding table
   real capacity? The measurement sides with the vocabulary law, and the reason
   is structural: an embedding row is read once per occurrence, a matrix in a
   block is read at every position.
9. **The unit, fixed by computation.** `nats/token` cannot cross vocabularies, so
   this section computes bits per byte for all four runs and re-reads §7's
   verdicts in it. `bpb = Σ(−log p) / Σ(token bytes)`, with the per-token byte
   costs summing to the corpus's raw byte count — each separator attributed by
   `tokenizer.py`'s own join rule, `<unk>` at 0 like any other special, and bytes
   taken from the raw words rather than a decode round-trip. If the vocabulary
   penalty survives the change of unit it is real; if it does not, §8's reading of
   the two laws changes with it. Either way the number is the deliverable, and the
   roadmap's Stage 5 metric arrives before Phase 2.
10. **Closing.** What survived, what the next post changes.

### Post 4 — RoPE and overtraining

Named only: positional encoding as the first architectural change, and
"overtraining" — the tokens-per-parameter ratio read in the other direction, where
a small model on a large corpus is the deliberate over-training a chat model
wants. Design deferred.

## Mechanical changes

The code and figure moves this arc requires, none of which is prose.

1. **Move the n-gram into the new folder, as `ngram.py`.**
   `femtochat/2026-12-06-implementation-of-femtochat/ngram_simple.py` →
   `femtochat/2026-12-24-the-n-gram-baseline/ngram.py`. The content is
   `ngram_simple.py` unchanged except for its paths: it carries its own
   `INPUT_DIR` / `DATA_DIR` / `load_tokens` resolved from
   `Path(__file__).resolve().parent`, and drops
   `from train import DATA_DIR, load_tokens`. `FEMTOCHAT_INPUT_DIR` must keep
   working, so the resolution rule is copied from `train.py` rather than
   reinvented.
2. **Archive the packed `ngram.py`.**
   `femtochat/2026-12-06-implementation-of-femtochat/ngram.py` →
   `femtochat/_archive/scripts/ngram.py`, a new `scripts/` kind beside
   `_archive/notebooks/`. It is moved, not deleted, and not renamed: the recorded
   commands keep their filename. Its `from train import ...` stops resolving there,
   which is accepted — it is kept as the provenance of the recorded numbers, and
   post 1's `ngram.py` becomes the reproduction path. Post 1's `REPORT.md` names
   where it went and which file produced each table.

   **Correction (2026-12-24):** an earlier draft of this step also had the
   implementation folder's `REPORT.md` recording the move. That `REPORT.md` never
   mentions the n-gram at all, so there was nothing there to update. The move is
   visible in git, and post 1's `REPORT.md` is the record.
3. **Rename the implementation folder and its assets.**
   `femtochat/2026-12-06-implementation-of-femtochat` → `.../2026-12-27-...`, and
   `assets/img/femtochat/2026-12-06-implementation-of-femtochat` →
   `.../2026-12-27-...`, deleting the old asset directory so no stale copy is
   served. `REPORT.md` holds absolute paths containing the old folder name, and
   so do the two `docs/plans/` documents that name it — the plans are historical
   records and are left alone; `REPORT.md` is updated, since it must run.
4. **Delete `output/logs/train-200k-10000.log`?** No — `REPORT.md` cites it as the
   one record of the superseded 512-vocabulary run. Left as is.
5. **Post 1 has no figures**, so its folder has no `output/figures/` and
   `sync_kaggle.sh figures` skips it.
6. **Post 3's folder** holds the derivation script (the two laws' constants and
   the prediction table) and no figures; it references post 2's
   `/assets/img/femtochat/2026-12-27-implementation-of-femtochat/ablation.png`.
   Nothing in `sync_kaggle.sh` or the deploy allowlist prevents a post from
   referencing another post's figure directory.

## Calls made here

- **Four posts, in the order above**, with post 2 re-dated to 2026-12-27.
- **Post 1 is figure-free**, to keep "small" honest.
- **Post 1 is based on exactly two papers** — Shannon 1948 and Chen & Goodman 1999
  — named to their equations inline rather than collected in a reading list at the
  end. The author asked for one or two that *introduce* the n-gram model, and no
  more; Kneser–Ney and the newer smoothing literature are deliberately out,
  although Chen & Goodman's own finding that additive smoothing is weak is worth
  conceding in the prose, since the code uses it.
- **The packed `ngram.py` is archived** to `femtochat/_archive/scripts/`, not
  deleted, so the recorded numbers keep a tracked producer and no two posts' folders
  hold a file named `ngram.py`.
- **Bits per byte is post 3's, computed**, not deferred and not its own post.
- **The author writes every post**, starting with the n-gram post. The plan
  produces structure, moves and `REPORT.md`s, never a dated file with an empty
  body.
- **Post 1 inlines the whole `ngram.py`**, with the split-at-the-class alternative
  noted if it reads heavy.
- **Post 3's folder holds the derivation script and no figures**; it references
  post 2's `ablation.png`.
- **Post 2 hands `ablation.png` to post 3**, so neither post shows the other's
  subject.
- **`REPORT.md` is updated for the folder rename; the executed `docs/plans/`
  are not.**
- **Post 1's folder gets a `REPORT.md`** holding the eight sweep numbers and the
  command that produced them, following the implementation folder's precedent.
  `output/` is gitignored except `output/figures/*.png`, so a log there would be
  neither tracked nor deployable.
- **The Chinchilla derivation encodes all three fits** — Approach 1/2,
  Approach 3, and Epoch AI's refit — and prints the band rather than a point
  estimate. The spread is roughly 3×, and the spread *is* the post's point about
  §8; picking one fit would hide it. Epoch AI's refit is cited, not recomputed.
- **Every date in the table is a publish-day placeholder.** Post 3's folder is
  named when its post file is named, not before.
- **If bits per byte is computed (Open call 2), the convention is the one that
  makes the denominator the corpus's byte count**: the sum of per-token byte
  costs equals the raw corpus bytes, with each separator attributed per
  `tokenizer.py`'s own join rule, and `<unk>` at 0 like any other special. The
  exact rule is read off `tokenizer.py`, not assumed.

## Open calls, now decided

All three were put to the author and answered.

1. **The fast `ngram.py` is archived, not deleted**, to
   `femtochat/_archive/scripts/ngram.py` — a new `scripts/` kind beside
   `_archive/notebooks/`, which is tracked and grouped that way already. The move
   settles the ambiguity the builder flagged: with the readable file inside post
   1's folder, a bare `ngram.py` is no longer a file two posts could mean.
   **Consequence to record:** the archived file's `from train import DATA_DIR,
   load_tokens` cannot resolve where it lands, so it stops being runnable in
   place. It is kept as provenance; post 1's `ngram.py` is the reproduction path,
   and `REPORT.md` says which file produced the table.
2. **Post 3 computes bits per byte**, as a section rather than a new post. It
   turns post 3's §9 from "the unit is wrong" into the answered vocabulary
   question, and puts the roadmap's Stage 5 metric in hand before Phase 2.
3. **The author writes every post; the plan prepares structure.** The n-gram post
   comes first, because it is the smallest and because everything else is read
   against it. No post file is created with front matter and an empty body — that
   is the defect this design exists to remove, and post 1's date is today, so it
   would go live the moment it committed.

## Verification

1. **`ngram.py` in the new folder reproduces the recorded sweep** at both
   vocabularies, from any working directory, with and without
   `FEMTOCHAT_INPUT_DIR` — the eight numbers in the table above.
2. **The agreement check** — **run 2026-12-24, passed exactly.** Both files, at
   `--order 4 --sweep --max-tokens 40000` on the full train split, printed the
   same four rows: 5.0869 / 3.2204 / 2.5822 / 2.3416, with the same tuned
   `lam` values 1.000 / 0.999 / 0.950 / 0.700. The `lam` agreement matters more
   than the cross-entropies: each file tuned independently on its own held-out
   slice and landed on the same weights, so what agrees is the whole model and
   not merely the arithmetic.

   This is what licenses the rest of the design: post 1 presents its own
   `ngram.py` as the producer of the table, and the packed file archives as
   provenance without costing the numbers their reproduction path.
3. **The renamed figure chain.** After the folder rename,
   `make_figures.py` still writes `output/figures/`, `sync_kaggle.sh figures`
   lands them in the renamed asset directory, and post 2's and post 3's
   references resolve. `bash tools/test.sh` builds and htmlproofs, which will
   catch a broken image path or a broken `include_source`.
4. **The empty post is gone.** After re-dating, the built site has no
   `Implementation of Femtochat` page until the body exists.
5. **No stale asset directory** survives the rename.
6. **`ruff check` and `ruff format --check`** from the repo root and from each
   post folder.
7. **Post 1's `REPORT.md` carries the eight numbers and the command**, so the
   post's headline table is reproducible from a tracked artifact rather than from
   a terminal transcript.

## References

[vocab-law]: https://arxiv.org/abs/2407.13623
[shannon]: https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
[chen-goodman]: https://doi.org/10.1006/csla.1999.0128
[chen-arxiv]: https://arxiv.org/abs/cmp-lg/9606011

## Left to the builder

- Where in the post each `{% include_source %}` goes, and which files post 2
  inlines versus quotes. The budget the earlier specs set — `train.py` fits on a
  page — still holds.
- The figures' exact captions and alt text.
- Whether post 2's samples are quoted in full or trimmed; `REPORT.md` holds them
  verbatim.
- The prose, throughout. The author writes it.
