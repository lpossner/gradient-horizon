# How big should the toy be? Deriving the next config from the scaling laws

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

Replaces the two-point fit the first draft of this spec used.

Throughput is what makes this a fixed point rather than a formula: a larger model
buys more FLOPs per second, so the budget and the answer are simultaneous.
$C = T(N) \cdot t$ and $N = \sqrt{C/120}$ are solved together, by iteration.

For reference, the two-point fit this replaces gives $T(N) = 4.6984\text{e}7
\cdot N^{0.5765}$ from 10.8 GFLOPS at 12,528 parameters and 159.6 GFLOPS at
1,334,272. **Every number below is provisional on that fit** and is regenerated
by the twenty-point measurement.

| budget | $N$ | $D$ | epochs over 42.81M |
|---|---|---|---|
| 2 h | 4,350,695 | 87,013,901 | 2.03 |
| **1 h** | **2,673,558** | **53,471,152** | **1.25** |
| single-epoch ceiling (43.7 min) | 2,140,549 | 42,810,972 | 1.00 |

The chosen budget is **1 hour**, which lands at 1.25 epochs — a much softer
version of the corpus problem than 2 hours, and the option taken is stated in the
post rather than assumed.

### The twenty datapoints

Twenty sizes from ~50K to ~6M parameters, each timed over a fixed, small number
of steps after warmup, fitting $T(N) = cN^{p}$ and reporting residuals.

They are **timed step-samples, not full runs.** A full compute-optimal run at
each of twenty sizes would cost about 5.2 hours and its largest point would *be*
the answer, which measures the target instead of deriving it. As samples it is
roughly five minutes: a 6M model at ctx 128 and batch 64 is under a second per
step, and 50 steps is 40 s.

- `ctx_len` 128, batch 64 and the depth/width aspect ratio held fixed; only
  $(d, \text{layers})$ vary. Otherwise $T$ is not a function of $N$ alone and
  shape differences swamp the fit.
- The sizes **bracket the derived target**, so the derivation extrapolates
  nothing.
- Warm up before timing, as the ablation design's benchmark did.
- Report the residuals, since the fit is the post's only soft number.

### The two runs

Both spend **1 hour**, both at $D = 53{,}471{,}152$ and the same $N$, and they
differ in **$V$ alone** — 1000 against 4000.

Holding the budget fixed instead would be confounded, because $N = 12Ld^2 + Vd$
means the two vocabularies need different $N$ for the same FLOP budget: at
$d \approx 160$ and $L = 8$ the two land about 18% apart. That would compare
model sizes while claiming to compare vocabularies. Fixing $N$ and $D$ instead
makes $N_v$ go 160K → 640K with $N_{nv}$ absorbing the difference, which is
exactly the allocation the vocabulary law makes a claim about.

The comparison is therefore a test of the law's **allocation** claim, not of two
independently optimal runs, and the post says so.

`V=4000` is the right second point because the ablation already measured it: at
1,334,272 parameters it made the loss *worse* (3.8075 → 4.1814), and the
vocabulary law's claim is that the allocation was wrong rather than the
vocabulary.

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
| the throughput measurement | `femtochat/<post>/measure_throughput.py` |
| the derivation | `femtochat/<post>/derive_scaling.py` |
| the two runs | `femtochat/<post>/train.py` |
| the figures | `femtochat/<post>/make_figures.py` → `output/figures/` |
| the numbers | `femtochat/<post>/REPORT.md` |
| the post | `_posts/<publish-date>-how-big-should-the-toy-be.md` |

`xxxx-xx-xx` until the post exists, per `CLAUDE.md`. The training post is dated
2026-12-28, so this one is later. **No post file is created here** — the arc's
rule is that no post carries a date until its body exists, and the author writes
the body.

`train.py` is the existing `2026-12-28-training-of-femtochat/train.py` with the
derived $N$ and $D$ added as a config, not a new trainer. Its `--config` presets
already carry `(vocab_size, emb_dim, n_heads, n_layers)`, and the flagless
decision that made it legible as a hand-written toy stays intact.

Figures follow the fixed chain: `train.py` → `output/tensorboard/<label>/` →
`make_figures.py` → `output/figures/*.png` → `bash tools/sync_kaggle.sh figures`
→ `assets/img/femtochat/<post>/`.

### The scripts

All `__main__` scripts with paths resolved from
`Path(__file__).resolve().parent`, per the rest of `femtochat/`.

`measure_throughput.py` builds and times the twenty sizes, fits $T(N) = cN^p$,
prints the table with residuals, and writes the fit into `REPORT.md`.

`derive_scaling.py --hours 1` takes the fit, iterates the fixed point, applies
$N = \sqrt{C/120}$, derives $V$, and prints the prediction table. Every constant
carries its provenance in its name — `CHINCHILLA_TOKENS_PER_PARAM`, `TAO_GAMMA`,
`TAO_N_NV_0` — so no number in the script is unattributed.

**$N_v^0$ is a problem.** Approach 2 needs it, and the paper states it only
inside a figure. Two ways round it: read it off the paper's released code, or
calibrate $\gamma$'s relation against the paper's own validation point
($N_{nv} = 2.87$B, $V^{opt} = 35$K at $1.2\text{e}21$ FLOPs). The script records
which was used and the post says so. If neither is recoverable, the vocabulary
section reports $V$ as a curve over $N_v^0$ rather than a point, which is honest
and still useful.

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
6. **The two runs.** `loss.png` with both curves on one axis, the table of final
   val/loss against the prediction, and the verdict on each row.
7. **How far outside the fits we are.** Chinchilla spans 70M–16B parameters and
   this lands at 2–5M. The vocabulary fit spans $V$ 4K–96K and was fit on BPE
   while the toy is word-level. The throughput fit is twenty points on one
   machine.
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

- The post's title. The arc's working title is "How big should the toy be?".
- The publish date, and therefore the folder name.
- Sequencing against BPE. The training post's REPORT says "the next post in the
  arc replaces this tokenizer with BPE", and this post is not that one. Either
  this post comes first and BPE follows, or the sentence is corrected.
- Whether the derived config becomes the toy's new default, or stays a config
  alongside `baseline`, `vocab`, `params` and `both`.

## Verification

1. `measure_throughput.py` runs from any working directory and prints twenty rows
   with residuals; the fit reproduces each point to within the reported error.
2. `derive_scaling.py --hours 1` prints the table above, regenerated from the
   measured fit rather than the provisional two-point one.
3. The fixed point converges — a different starting $N$ gives the same answer.
4. The corpus figures match a direct count of `input/tinystories-dataset/`.
5. Both runs log the same $N$ and $D$ and differ only in $V$; `REPORT.md` records
   each run's final val/loss against its prediction.
6. `make_figures.py` writes `output/figures/loss.png`, `sync_kaggle.sh figures`
   mirrors it, and the post's image path resolves.
7. `ruff check` and `ruff format --check` pass.
8. `bash tools/test.sh` builds and htmlproofs after the post is written.
