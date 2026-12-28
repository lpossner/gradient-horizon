# femtochat: what an hour of MPS compute is worth

A compute budget in FLOPs is not a wall-clock budget, so before anything can be
derived from a time goal, the machine has to be measured. This file records that
measurement and the fit it produces, the derivation built on it, and the two runs
that test the derivation. It also records the three designs and one calculation
that were discarded on the way, because a number whose alternatives are invisible
is a number nobody can check.

## Insights

**1. Measure the machine before trusting a time budget.** Ten pairs at the same
`6ND` differed in wall clock by **1.36–1.55×**, entirely from the shape of the
model spending them. "An hour of compute" is not a quantity until the machine has
been measured, and this fit is M1-specific — a Kaggle T4 run needs its own.

**2. Throughput depends on shape, not only size.** The residuals cluster by
width: `d=128` ran 2–8% slower than the fit all six times it was timed, `d=224`
6–10% faster both times. A power law in `N` cannot represent that, because `N`
does not determine a model's width. For a bigger run, measure along the shape
family it will actually use.

**3. Chinchilla's loss function does not transfer below ~70M parameters.** It
predicts **7.01** nats at this config against a measured **1.8594**, because the
`A/N^0.34` term alone evaluates to 2.57 and exceeds the total. Only the 20-token
ratio survives the extrapolation. Do not quote an absolute loss from that fit.

**4. The vocabulary law's direction held.** It put the optimum at ~1,670 with a
band of 875–3,054, so it called V=1000 the better run, and V=1000 won by **0.1264
nats**. Bands, not points — the margin confirms a direction, not a location.

**5. The corpus binds before the budget does.** One hour wanted 58.5M tokens from
a 42.8M corpus, so the run trained **1.37 epochs**. The single-epoch ceiling is
37.9 minutes. A longer run needs more text, not a longer clock.

**6. Word-level tokenization makes the vocabulary comparison clean, and BPE will
undo that.** Both vocabularies produce exactly 42,810,972 train and 4,534,219
validation tokens, so bits per byte ranks them identically to nats/token and no
conversion is needed. A subword tokenizer reintroduces the moving denominator.

**7. The derived size was never tested.** `N = 2.92M` came from the laws and was
never compared against a 1.5M or 5M config running the same hour. That is the
next experiment, and the cheapest one available.

**8. One hour buys an honest run on this machine.** 2.9M parameters, 58.5M tokens,
58–61 minutes, one command. Anything larger should be assumed to need a different
machine until the same three steps are repeated on it.

## The command

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2027-01-03-scale-the-first-iteration-of-femtochat/measure_throughput.py
```

Locally on an M1 Mac via PyTorch MPS. About 22 minutes. Writes
`throughput.json` beside itself.

## The design

Ten compute budgets, each spent two ways. Both members of a pair cost the same
`6ND` FLOPs and differ in how they split it between parameters and tokens, so a
pair is the experiment: **equal compute, unequal wall clock**. The twenty
allocations are also the twenty timing points the fit is drawn from.

`ctx_len` 128 and batch 64 throughout, matching the trainer, so 8,192 tokens per
step. Depth is fixed at 6 and head count at 4; only width varies, across
`d ∈ {96, 128, 160, 192, 224, 256}`, from 779,520 to 5,027,840 parameters. Every
allocation is warmed up for 10 steps before its timed block.

## The twenty allocations

| FLOPs | d | params | steps | actual | vs predicted | GFLOPS |
|---|---|---|---|---|---|---|
| 4.94e12 | 96 | 779,520 | 129 | 37.4s | 1.15× | 132.1 |
| 4.94e12 | 128 | 1,334,272 | 75 | 24.1s | 0.94× | 203.9 |
| 5.98e12 | 128 | 1,334,272 | 91 | 29.9s | 0.96× | 199.9 |
| 5.98e12 | 192 | 2,886,144 | 42 | 21.1s | 0.94× | 282.1 |
| 7.22e12 | 160 | 2,036,480 | 72 | 33.7s | 1.07× | 213.9 |
| 7.22e12 | 224 | 3,883,264 | 38 | 24.5s | 1.02× | 296.4 |
| 8.73e12 | 192 | 2,886,144 | 62 | 31.2s | 0.95× | 282.0 |
| 8.73e12 | 256 | 5,027,840 | 35 | 22.9s | 0.90× | 378.5 |
| 1.06e13 | 96 | 779,520 | 276 | 79.0s | 1.13× | 133.9 |
| 1.06e13 | 128 | 1,334,272 | 161 | 52.5s | 0.95× | 201.1 |
| 1.28e13 | 128 | 1,334,272 | 195 | 66.6s | 1.00× | 191.9 |
| 1.28e13 | 192 | 2,886,144 | 90 | 45.2s | 0.94× | 282.3 |
| 1.54e13 | 160 | 2,036,480 | 154 | 68.3s | 1.02× | 225.5 |
| 1.54e13 | 224 | 3,883,264 | 81 | 49.7s | 0.97× | 311.2 |
| 1.87e13 | 192 | 2,886,144 | 131 | 62.7s | 0.90× | 296.5 |
| 1.87e13 | 256 | 5,027,840 | 75 | 46.0s | 0.84× | 402.5 |
| 2.25e13 | 96 | 779,520 | 589 | 170.0s | 1.14× | 132.8 |
| 2.25e13 | 128 | 1,334,272 | 344 | 113.3s | 0.96× | 199.1 |
| 2.73e13 | 128 | 1,334,272 | 416 | 137.1s | 0.96× | 199.0 |
| 2.73e13 | 192 | 2,886,144 | 192 | 91.4s | 0.89× | 298.1 |

`vs predicted` compares against the nine-point fit of the design this replaced,
which is why it drifts; the fit below is drawn from these twenty points.

## Equal FLOPs is not equal time

| FLOPs | narrow | wide | spread |
|---|---|---|---|
| 4.94e12 | d=96 · 37.4s | d=128 · 24.1s | 1.55× |
| 5.98e12 | d=128 · 29.9s | d=192 · 21.1s | 1.42× |
| 7.22e12 | d=160 · 33.7s | d=224 · 24.5s | 1.38× |
| 8.73e12 | d=192 · 31.2s | d=256 · 22.9s | 1.36× |
| 1.06e13 | d=96 · 79.0s | d=128 · 52.5s | 1.50× |
| 1.28e13 | d=128 · 66.6s | d=192 · 45.2s | 1.47× |
| 1.54e13 | d=160 · 68.3s | d=224 · 49.7s | 1.37× |
| 1.87e13 | d=192 · 62.7s | d=256 · 46.0s | 1.36× |
| 2.25e13 | d=96 · 170.0s | d=128 · 113.3s | 1.50× |
| 2.73e13 | d=128 · 137.1s | d=192 · 91.4s | 1.50× |

Ten for ten, at five different scales: spending a fixed FLOP budget on a narrower
model and more tokens costs 36–55% more wall clock than spending it on a wider
model and fewer tokens. The spread does not shrink or grow systematically with
the budget, which is the point — it is a property of the model's shape, not of
the scale.

## The fit

```
seconds_per_step = 4.628960e-04 * params^0.4697
```

Worst residual 10.50%, over twenty allocations spanning 6.4× in parameters.

**The residuals are not noise, and this is the measurement's most important
result.** They cluster by width:

| d | params | residuals | sign |
|---|---|---|---|
| 96 | 779,520 | −6.55, −5.26, −6.06 | all negative |
| 128 | 1,334,272 | +8.48, +6.36, +7.02, +2.14, +5.96, +5.92 | all positive |
| 160 | 2,036,480 | −9.03, −4.09 | both negative |
| 192 | 2,886,144 | −0.28, −0.32, −0.23, +4.80, +5.37 | mixed |
| 224 | 3,883,264 | −10.50, −6.00 | both negative |
| 256 | 5,027,840 | −0.33, +6.01 | mixed |

A width carries a characteristic offset of up to ±8%, and the same width timed at
three different budgets reproduces that offset. A power law in `N` cannot
represent this, because it has no way to know a model's width from its parameter
count. So the fit is mis-specified: `T` is a function of shape as well as size,
and `N` alone is not a sufficient statistic.

The practical consequence is that any wall-clock prediction derived from this fit
carries roughly ±10%, and the post must say so. The alternative — fitting shape
as a second variable — needs more than twenty allocations, and is not what this
post is for.

Repeatability, independent of the fit: the same width timed at different budgets
agrees to within about 5%. `d=192` gave 282.1, 282.0, 282.3 and 296.5, 298.1;
`d=128` gave 203.9, 199.9, 201.1, 191.9, 199.1, 199.0.

## Two designs this replaced

**Twenty sizes with depth varying.** The first sweep held `head_dim` at 32 and
let `n_layers` follow the width, spanning 211K to 6.5M parameters. It fitted
`T(N) = 2.88e-5 · N^0.6615` with a **26% worst residual**, because two shapes with
nearly identical parameter counts ran 42% apart per step: `(160, 6)` at 2,036,480
parameters took 205.7 GFLOPS against `(192, 4)` at 1,996,416 taking 292.5. Depth
was a second variable and the fit was measuring both. Fixing depth is what
removed it.

**Twenty allocations with a wider width family.** Equal-FLOP pairs across a 13×
width range cannot all be given a timable number of steps: at the small budgets
the wide model's token share rounds to one step, and one step has no measurable
duration. The family was narrowed to bracket the derived target, and a floor of
20 steps added.

An earlier version of this script also timed each shape three times and kept the
fastest, on the theory that interference only ever makes a step slower. The
longer allocations here made that unnecessary — the within-width repeatability is
about 5% either way — and the repeats were dropped to keep the run under half an
hour.

## The derivation

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2027-01-03-scale-the-first-iteration-of-femtochat/derive_scaling.py --hours 1
```

At a one-hour budget:

| Quantity | Value |
|---|---|
| Compute | 1.025e15 FLOPs |
| Parameters | **2,923,135** |
| Tokens | **58,462,709** |
| Steps at 8,192 tokens/step | **7,137** |
| Epochs over 42,810,972 | **1.37** |

Chinchilla's 20 tokens per parameter gives $D = 20N$, so $C = 6ND$ collapses to
$C = 120N^2$ and the size follows from the budget alone. **58.5M tokens is 1.37
epochs, so the hour wants more tokens than the corpus holds.** The run repeats
data, and the post says so.

The largest single-epoch budget this corpus supports is **37.9 minutes**, which
buys 2,140,549 parameters. The derivation does not take that option; it states
the cost of the hour it was given instead.

### The size of the vocabulary

The vocabulary law's Approach 2 gives $N_v^{opt} = N_v^0 (N_{nv}/33\text{e}6)^{0.83}$,
solved here to a fixed point.

| Quantity | Value |
|---|---|
| $N_v^{opt}$ | 320,635 parameters |
| $N_{nv}$ | 2,602,500 parameters |
| $V^{opt}$ at $d = 192$ | **1,670 tokens** |

$N_v^0$ is the derivation's softest input, because the paper states it only
inside a figure. It is calibrated here from the paper's own validation point
($N_{nv} = 2.87\text{e}9$, $V^{opt} = 35{,}000$ at $d = 3072$), which places it at
2.64e6. The band across 0.5×, 1× and 2× that value:

| $N_v^0$ | $N_v$ | $V$ at $d = 192$ |
|---|---|---|
| 0.5× | 168,080 | 875 |
| 1× | 320,635 | 1,670 |
| 2× | 586,422 | 3,054 |

**The optimum at ~1,670 sits between the two vocabularies this post trains.**
V=1000 lies below it and V=4000 well above, so the law predicts V=1000 wins, and
the two runs bracket the prediction rather than testing it at a single point. The
band is wide enough (875–3,054) that only the 4,000 end is clearly outside it,
which is what makes the comparison falsifiable at all.

### The shape

`pick_shape` searches only width, because depth and head count are the family the
throughput was measured on and staying inside it keeps the fit's error near the
~5% it shows there. It lands on $d = 192$, $L = 6$, $n_{heads} = 4$ — 2,654,208
non-vocabulary parameters, **1.99% above** what the vocabulary law asked for.
$d = 192$ is one of the twenty measured shapes, so no extrapolation is involved.

Held fixed across both runs: `emb_dim=192`, `n_heads=4`, `n_layers=6`, `steps=7,137`.
They differ in `vocab_size` alone.

```
RunConfig(vocab_size=1_000, emb_dim=192, n_heads=4, n_layers=6, steps=7_137)
RunConfig(vocab_size=4_000, emb_dim=192, n_heads=4, n_layers=6, steps=7_137)
```

Predicted wall clock is $7{,}137 \times 4.629\text{e-}4 \times 2{,}923{,}135^{0.4697}
= 3{,}598$ s, or 60.0 minutes. The runs are step-counted, so this is a prediction
and not a control; if they land far from it, the throughput fit is wrong and that
is a finding rather than a failure.

### One correction to the spec

The spec describes the budget as a fixed point solved by iteration. It is not.
$C = 6ND$ does not depend on the machine — $D$ tokens cost $6ND$ whatever the
clock — so only the *time* depends on throughput, and

$$t = \frac{D}{\text{tokens per step}} \cdot cN^{p} = \frac{20c}{8192} N^{p+1}$$

is closed form. The iteration in the first draft came from treating the fit's
seconds-per-step as a FLOP rate, which it is not. The correction makes the
derivation simpler without changing the answer, and the same relation is what
makes throughput worth measuring at all. With $p$ at 0.47 rather than 1, time
grows as $N^{1.47}$, and a constant-FLOP/s assumption would overstate the size an
hour buys.

## The two runs

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/train.py --config scaling-v1000

# V=4000 reads the other corpus. The override must be ABSOLUTE: prepare()
# feeds it straight into Path(...), so a relative value resolves against the
# caller's working directory and rebuilds the V=1000 bins in place.
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v4000" \
  femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/train.py --config scaling-v4000
```

Everything but the vocabulary is identical: `emb_dim=192`, `n_heads=4`,
`n_layers=6`, 7,137 steps of 8,192 tokens, so 58,466,304 tokens each.

| | V=1000 | V=4000 |
|---|---|---|
| Parameters | 2,846,208 | 3,422,208 |
| Final train loss | 2.0272 | 2.1751 |
| **Final val loss** | **1.8594** | **1.9858** |
| Best val loss | 1.8590 (step 7000) | 1.9858 (step 7136) |
| Wall clock | 58.0 min | 61.3 min |
| Predicted wall clock | 59.2 min | 64.6 min |
| Compute | 9.99e14 FLOPs | 1.20e15 FLOPs |

**The prediction holds.** The vocabulary law put the optimum at ~1,670 tokens
with a band of 875–3,054, so it called V=1000 the better of the two. V=1000 wins
by **0.1264 nats**, and the gap narrowed over the run rather than widening
(0.190 → 0.154 → 0.152 → 0.126 at steps 2000, 3750, 4000 and 6000).

For reference: the n-gram count table scores 2.3416 at V=1000 and 2.6381 at
V=4000, and the earlier 1,334,272-parameter run finishes at 1.9338. This run
beats the count table by 0.482 nats and the smaller transformer by 0.074.

### The comparison needs no unit conversion

Bits per byte is the usual fix when comparing losses across vocabularies, because
a larger BPE vocabulary turns the same text into fewer tokens and the denominator
moves. **It does not move here.** A word-level tokenizer splits identically at any
vocabulary, which this project measured directly: both roots hold 42,810,972 train
and 4,534,219 validation tokens. The text is the same, so the byte count is the
same, and bits per byte is `loss × tokens / bytes` with both factors fixed. It
therefore ranks the two runs exactly as nats/token does.

The vocabulary penalty is real and not an artifact of the unit. The arc design
had pencilled in a section to compute bits per byte and re-read the verdicts in
it; that section is unnecessary for a word-level tokenizer, which is worth saying
because the intuition it rests on is sound for the BPE tokenizer a later post
introduces.

### What the runs cost against what was predicted

Both finished faster than the fit predicted, and the V=4000 run more so:

| | params | measured s/step | predicted |
|---|---|---|---|
| V=1000 | 2,846,208 | 0.4877 | 0.498 |
| V=4000 | 3,422,208 | 0.5150 | 0.543 |

The two runs differ only in embedding size, which is an axis the throughput sweep
never varied. The fit says the 20% parameter increase should cost 9.0% more per
step; it cost 5.6%. The fit over-predicts the wider-embedding penalty by about
half, which is the residual-structure problem showing up where it matters, since
the embedding table *is* the difference between these two runs.

Both land inside the ±10% the measurement advertised, V=4000 at the edge of it.

### The corpus was not damaged

`shasum -a 256` over `input/tinystories-dataset/*.bin` is identical before and
after both runs. The V=4000 run printed `Using cached bins in
.../input/v4000/tinystories-dataset` and never touched the V=1000 corpus that the
four published ablation runs are measured on.

## Provenance

The event files are gitignored. `throughput.json` is tracked and holds the fit,
the twenty allocations and the schedule behind them; `derive_scaling.py` reads
the fit from it and nothing else. Every number above comes from those two.
