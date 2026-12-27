# Scale the first iteration of Femtochat — deriving the config from the scaling laws

Date: 2026-12-27
Status: awaiting approval
Relates to: `docs/roadmap.md` (Phase 0's "publish each milestone"),
`docs/specs/2026-12-24-blog-arc-design.md` (post 3, amended here),
`docs/specs/2026-12-22-vocab-and-capacity-ablation-design.md` (the measured
throughput points), `femtochat/2026-12-28-training-of-femtochat/REPORT.md`
(the run this scales up from)

## Intent

A post that spends a fixed wall-clock budget as well as it can, by deriving the
model size, the token count and the vocabulary size from two papers instead of
guessing them — and then spending the budget to test the derivation.

The arc design had post 3 fix the token count at the corpus and sweep the config.
This fixes the **time budget** instead. The two framings disagree by more than
10× — fixed at $D = 42{,}810{,}972$ Chinchilla puts the optimum at 0.6M–2.1M
parameters, fixed at the compute the existing run already spends it puts it at
0.2M–0.36M — and the second is the one that answers "how do I spend an hour".

The post has three movements: measure the machine, derive the config, spend the
hour twice and compare.

## Goals

- A derivation whose only free input is a wall-clock budget.
- Every number reproducible from a committed command, per the arc's rule.
- A prediction table whose rows can lose, followed by the runs that test them.
- Two loss curves, and the derivation's verdict on each.

## Non-goals

- Writing the prose. The author writes the post.
- Re-deriving the papers. The constants are read off, not re-fit.
- Bits per byte. That belongs with the vocabulary verdict and needs a subword
  tokenizer to be meaningful.

## Anti-goals

- **A budget that is not a number of FLOPs.** Wall clock is the input; every step
  after it is FLOPs.
- **A throughput model fitted to two points.** Replaced here by a measurement.
- **A sweep that measures its own answer.** See **The twenty datapoints**.
- **Two runs that differ in more than the vocabulary.** See **The two runs**.
- **Presenting an extrapolation as a fit.** Every law here is evaluated outside
  its fitted range, and the post says by how much.
- **Silently changing the corpus.** Growing it would invalidate the n-gram
  baseline and all four ablation runs that earlier posts publish.

## Constraints

### The papers, with provenance

**Chinchilla** (Hoffmann et al., 2022, arXiv:2203.15556). Eq. 10 is
$\hat L(N,D) = E + A/N^{\alpha} + B/D^{\beta}$ with $E = 1.69$, $A = 406.4$,
$B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$. Checked against the paper's own
model: at $N = 70\text{e}9$, $D = 1.4\text{e}12$ the fit returns 1.937 nats,
against the reported ~1.94.

The post uses **only the 20-tokens-per-parameter heuristic**, the paper's
headline claim that model size and training tokens should double together. Under
$C \approx 6ND$ it gives

$$C = 6ND = 6N \cdot 20N = 120N^2 \qquad\Longrightarrow\qquad
N = \sqrt{C/120},\quad D = 20N$$

The band the arc design asked for is deliberately dropped. Chinchilla's
Approaches 1/2, Approach 3 and Epoch AI's refit spread over roughly 14–25
tokens/param; taking 20 only is simpler and is the number the paper is known for.
The uncertainty does not vanish, it moves into the throughput measurement.

**Scaling Laws with Vocabulary** (Tao et al., NeurIPS 2024, arXiv:2407.13623).
Parameters split as $N = N_{nv} + N_v$ with $N_v = Vd$, explicitly **not**
$2Vd$. Approach 2 gives

$$N_v^{opt} = N_v^0 \left(\frac{N_{nv}}{N_{nv}^0}\right)^{\gamma}$$

with $\gamma = 0.83$ and $N_{nv}^0 = 33$M. Approach 3's loss is
$\mathcal{L}_u = -E + A_1/N_{nv}^{\alpha_1} + A_2/N_v^{\alpha_2} + B/D^{\beta}$
with $A_1 = 1.831$, $A_2 = 0.196$, $B = 2.124$, $E = 5.533$,
$\alpha_1 = \beta = 0.447$, $\alpha_2 = 0.671$, and $D = H f(V)$ with
$f(V) = a\ln^2 V + b\ln V + c$, $a = 0.0064$, $b = -0.1581$, $c = 1.2047$.

### Measured: the corpus

| quantity | value |
|---|---|
| stories | 200,000 train, 200,000 val |
| train tokens | **42,810,972** |
| val tokens | **4,534,219** |
| characters | **~1.86e8** |
| characters per token | 4.35 |
| word types | 22,943 |

The token count is **identical at V=1000 and V=4000**, measured, because a
word-level split is the same split whatever the vocabulary: V changes how many of
those tokens are `<unk>`, not how many there are.

**This is load-bearing.** The vocabulary law's compression mechanism,
$D = Hf(V)$, assumes a subword tokenizer, where a larger V turns the same
characters into fewer tokens. At word level $f$ is a constant 0.23 tokens per
character and no choice of V buys a single extra token. So the vocabulary law
contributes its **parameter-allocation** half here — how much of $N$ the
embedding table should hold — and not its compression half. The compression half
is what BPE unlocks, which is the arc's next subject.

### Measured: the machine

Ten compute budgets, each spent two ways at the same $6ND$ — a narrow model on
more tokens against a wide model on fewer. That pairing is both the experiment
(equal compute, unequal wall clock) and the source of the twenty timing points.

Depth held at 6 and head count at 4, width varying over six values from 779,520
to 5,027,840 parameters. `ctx_len` 128 and batch 64, matching the trainer, so
8,192 tokens per step. About 22 minutes.

The fit is $T(N) = cN^{p}$ with $c = 4.629\text{e-}4$ and $p = 0.4697$, worst
residual **10.5%**. **The residuals are structured, not noisy**: each width
carries a characteristic offset that reproduces across budgets, so a power law in
$N$ is mis-specified — $N$ does not determine a model's width. Predictions carry
~±10% generally and ~±5% at the derived config, which sits on one of the measured
widths. The post reports the limitation rather than smoothing it.

**The budget is closed form, not a fixed point.** $C = 6ND$ does not depend on
the machine — $D$ tokens cost $6ND$ whatever the clock — so only the *time* does:

$$t = \frac{D}{\text{tokens per step}} \cdot cN^{p} = \frac{20c}{8192}N^{p+1}$$

An earlier draft of this spec described solving a fixed point by iteration, which
came from treating the fit's seconds-per-step as a FLOP rate. The correction makes
the derivation simpler without changing the answer, and the relation is still why
throughput has to be measured: with $p$ at 0.47 rather than 1, time grows as
$N^{1.47}$, and assuming a constant FLOP/s rate would be assuming $p = 1$ and
would overstate the size a budget buys.

| budget | $N$ | $D$ | epochs over 42.81M |
|---|---|---|---|
| 2 h | 4,686,961 | 93,739,222 | 2.19 |
| **1 h** | **2,923,135** | **58,462,709** | **1.37** |
| single-epoch ceiling (37.9 min) | 2,140,549 | 42,810,972 | 1.00 |

The two-point fit this replaced gives $N = 2{,}812{,}538$ at an hour, 4% below the
measured answer.

At the chosen **1 hour** budget the derivation wants 1.37 epochs, so the run
repeats data. The post states that rather than hiding it.

### The twenty datapoints

Twenty allocations: ten budgets, each spent two ways. The pairs cycle through
four width pairings — $(96, 128)$, $(128, 192)$, $(160, 224)$, $(192, 256)$ —
each a factor of roughly two in parameters, and the budget varies across them.

They are **timed step-samples, not full runs.** A full compute-optimal run at each
of twenty sizes would cost about 5.2 hours and its largest point would *be* the
answer, which measures the target instead of deriving it.

- Depth, head count and the depth/width ratio held fixed; only width varies.
  Otherwise $T$ is not a function of $N$ alone and shape differences swamp the fit.
- Widths **bracket the derived target**, so the derivation extrapolates nothing.
- Ten warmup steps before each timed block, as the ablation design's benchmark did.
- A floor of 20 steps per allocation, because a one-step run has no measurable
  duration. The floor is what stops the width family at 256.

### The two runs

Both spend about an hour, both at $D = 58{,}466{,}304$ (7,137 steps) and the same
architecture, and they differ in **$V$ alone** — 1000 against 4000.

**$N_{nv}$ is held fixed, not $N$.** At $d = 192$ and $L = 6$ the non-vocabulary
parameters are 2,654,208 in both runs; $N_v = Vd$ goes 192,000 → 768,000, so the
total goes 2,846,208 → 3,422,208. That is the paper's own Approach 1
methodology, which groups by $N_{nv}$ and varies $V$ within a group.

An earlier draft of this spec said $N$ was held fixed with $N_{nv}$ absorbing the
difference. That is the opposite, and it would have compared two model sizes while
claiming to compare vocabularies; it also contradicts the paper being applied.

Two consequences to state rather than hide. The runs do different amounts of
compute — 9.99e14 against 1.20e15 FLOPs — because the wider embedding is real
capacity, which is exactly what the law is about. And their wall clocks will
differ, so "an hour" is the budget the derivation was given, not a stopwatch.

The comparison tests the law's **allocation** claim, not two independently
optimal runs, and the post says so.

`V=4000` is the right second point because the ablation already measured it: at
1,334,272 parameters it made the loss *worse* (3.8075 → 4.1814), and the
vocabulary law's claim is that the allocation was wrong rather than the
vocabulary. The derived optimum of ~1,670 sits between the two, so the runs
bracket the prediction.

## Approaches

**A. Measure, derive, then spend the hour twice.** The post measures the machine,
states the laws, prints the prediction table, runs both configurations, and
compares against the prediction. **Chosen.**

**B. Derivation only, run deferred.** Smaller and safer, but the arc's rule is
that every milestone publishes numbers, and a prediction table with no run behind
it is exactly the "reading list and no logged run" failure the roadmap names as
an anti-goal.

**C. Diagnosis-first.** Lead with "the toy is ~200× too small" and back-fill the
laws. Rejected: the arc design rejected this shape for post 3 already, and it
buries the method, which is what the post exists to teach.

## Design

### Files

| what | where |
|---|---|
| the throughput measurement | `femtochat/2027-01-03-scale-the-first-iteration-of-femtochat/measure_throughput.py` |
| the derivation | `femtochat/2027-01-03-.../derive_scaling.py` |
| the fit | `femtochat/2027-01-03-.../throughput.json` |
| the two configs | `femtochat/2026-12-28-training-of-femtochat/train.py` |
| the figure | `femtochat/2026-12-28-training-of-femtochat/make_figures.py` → `output/figures/scaling.png` |
| the numbers | `femtochat/2027-01-03-.../REPORT.md` |
| the post | `_posts/2027-01-03-scale-the-first-iteration-of-femtochat.md` |

The folder carries the post's date rather than `xxxx-xx-xx`, since the post file
exists. The author writes the body; the opening is drafted and the rest follows
the structure below.

**The configs go into the existing trainer, not a new one.** `RunConfig` gains a
`steps` field, the four ablation configs keep `steps=10_000` so their published
results are unchanged, and the two scaling configs carry the derived geometry.
The flagless decision that made the trainer legible stays intact.

**The figure lives in the training post's asset directory**, because that is
where the runs' code and events are. The arc design explicitly allows a post to
reference another post's figures, and this is preferable to a second copy of the
trainer — which is the repo's "divergent copies" anti-goal.

Figures follow the fixed chain: `train.py` → `output/tensorboard/<label>/` →
`make_figures.py` → `output/figures/*.png` → `bash tools/sync_kaggle.sh figures`
→ `assets/img/femtochat/<post>/`.

`make_figures.py` gains `ABLATION_RUNS` and `SCALING_RUNS` alongside `RUNS`,
because `ablation_fig()` previously drew every entry in `RUNS` and would have put
two more curves on a published figure. A plain run still regenerates `loss.png`
and `ablation.png` byte for byte.

### The scripts

All `__main__` scripts with paths resolved from
`Path(__file__).resolve().parent`, per the rest of `femtochat/`.

`measure_throughput.py` schedules and times the twenty allocations, fits
$T(N) = cN^p$, prints the table with residuals, and writes the fit to
`throughput.json`. `--plan` prints the schedule without running it.

`derive_scaling.py --hours 1` reads that fit, solves the budget in closed form,
derives $V$, and prints the prediction table plus the two `RunConfig` lines. Every
constant carries its provenance in its name — `CHINCHILLA_TOKENS_PER_PARAM`,
`TAO_GAMMA`, `TAO_N_NV_0`, `CORPUS_TRAIN_TOKENS` — so no number in the script is
unattributed. It refuses a non-positive `--hours` and a missing `throughput.json`
with a message naming the fix.

**$N_v^0$ was calibrated, not read off the paper.** The paper states it only
inside a figure. It is set to 2.64e6 from the paper's own validation point
($N_{nv} = 2.87$B, $V^{opt} = 35$K at $d = 3072$), and the script prints $V$
across 0.5×, 1× and 2× that value so the post reports the band — 875, 1,670,
3,054 at $d = 192$ — rather than a single number. Every assumption in that chain
is in a comment beside the constant.

### The post

Structure only. The author writes the prose.

1. **Introduction.** A toy that plateaued, an hour to spend, and two papers that
   disagree about how to spend it. Name the reframing from the arc's earlier
   "is it badly built or badly sized" to the sizing half alone.
2. **Measure the machine first.** The twenty runs, the fit, the residuals, and
   why throughput cannot be assumed constant: 10.8 GFLOPS at 12.5K parameters
   against 159.6 at 1.33M. This section exists because it is the post's one
   genuinely surprising mechanic.
3. **Chinchilla, and the 20:1 heuristic.** Eq. 10, the constants, the $6ND$
   constraint, and how 20 tokens per parameter collapses the derivation to
   $N = \sqrt{C/120}$. State plainly that the band was dropped and what that
   costs.
4. **The vocabulary law.** The $N_{nv}$/$N_v$ split, $Vd$ not $2Vd$ and what
   tying has to do with it, Approach 2's $\gamma$, and — this is the section that
   earns the post — why its compression half does not apply to a word-level
   tokenizer.
5. **The prediction table.** Numbered rows, each phrased so it can lose.
6. **The two runs.** `scaling.png` with both curves on one axis, the table of
   final val/loss against the prediction, and the verdict on each row.
7. **How far outside the fits we are.** Chinchilla spans 70M–16B parameters and
   this lands at 2.9M. The vocabulary fit spans $V$ 4K–96K and was fit on BPE
   while this tokenizer is word-level. The throughput fit is twenty allocations
   on one machine, with residuals structured by width.
8. **The corpus, and 1.25 epochs.** Why 1.25 is inside what repetition tolerates
   and 2.03 probably is not, with Muennighoff et al., *Scaling Data-Constrained
   Language Models* (arXiv:2305.23036) as the source — to be read before the
   claim is made, per the roadmap's papers-on-demand rule.
9. **Closing.** What survived, and what the next post changes.

## Calls made here

- **Fixed compute, not fixed tokens**, per the author's decision. The arc
  design's post 3 is amended accordingly.
- **20:1 only.** Chinchilla's Approaches 1/2, Approach 3 and Epoch AI's refit are
  out; the spread moves into the measured throughput instead.
- **Twenty timed samples, not twenty runs**, sized to bracket the target.
- **1 hour**, landing at 1.25 epochs.
- **$N$ and $D$ fixed, $V$ varied**, so the two runs differ in one thing.
- **The vocabulary law's parameter-allocation half only**, because its compression
  half needs a subword tokenizer.
- **Chinchilla sets $D$**, and the vocabulary law sets $V$, which resolves the
  circularity in the stated order: $N = \sqrt{C/120}$ already implies $D = 20N$,
  so "derive tokens" is not a separate step, and reporting $D/N$ back against 20
  is a check rather than a restatement.
- **The existing `train.py` gains a config**, rather than a new trainer being
  written.
- **No prose.**

## Left to the author

- The publish date. The file carries 2027-01-03, which is a placeholder: the post
  grows past it, and it auto-publishes on that date if it is not moved. Renaming
  the date renames the folder with it.
- The prose after the opening. The author writes it.
- Sequencing against BPE. The training post's REPORT says "the next post in the
  arc replaces this tokenizer with BPE", and this post is not that one.
- Whether the derived config becomes the default, or stays a config alongside
  `baseline`, `vocab`, `params`, `both` and the two `scaling-*`.

## Verification

1. `measure_throughput.py` runs from any working directory and prints twenty
   allocations with residuals; the fit reproduces each point to within the
   reported error. `--plan` prints the schedule without running it.
2. `derive_scaling.py --hours 1` prints the table above. It refuses `--hours 0`
   and a missing `throughput.json`, each naming the fix.
3. The vocabulary law's iteration converges from any seed that does not exceed
   the total parameter count, and asserts rather than returning a bad seed.
4. The corpus figures match a direct count of `input/tinystories-dataset/`.
5. Both runs hold `emb_dim`, `n_heads`, `n_layers` and `steps` fixed and differ
   only in `vocab_size`; `REPORT.md` records each run's final val/loss against
   its prediction and its actual wall clock.
6. The V=1000 bins hash identically before and after the V=4000 run.
7. `make_figures.py --scaling` writes `output/figures/scaling.png`, leaves
   `loss.png` and `ablation.png` untouched, `sync_kaggle.sh figures` mirrors it,
   and the post's image path resolves.
8. `ruff check` and `ruff format --check` pass.
9. `bash tools/test.sh` builds and htmlproofs after the post is written.
