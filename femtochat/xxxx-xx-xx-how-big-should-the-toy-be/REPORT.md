# femtochat: what an hour of MPS compute is worth

The post's first movement. A compute budget in FLOPs is not a wall-clock budget,
so before anything can be derived from a time goal, the machine has to be
measured. This file records that measurement, the fit it produces, and the two
designs it replaced.

## The command

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/xxxx-xx-xx-how-big-should-the-toy-be/measure_throughput.py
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

Worst residual 10.50%, over twenty points spanning 6.4× in parameters.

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

## What an hour buys

Solving the fixed point with the fit above, `N = 2,923,135` parameters and
`D = 58,462,709` tokens, or 1.37 epochs over the corpus's 42,810,972. That is
**provisional** — `derive_scaling.py` performs the derivation properly, including
the vocabulary law. It is recorded here only because it is the number the
measurement exists to produce.

Note the epoch count. At an hour the derivation wants more tokens than the corpus
holds, so the run either repeats data or the budget drops to the ~44-minute
single-epoch ceiling.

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

## Provenance

The event files are gitignored; `throughput.json` is tracked and holds the fit,
the twenty points, and the schedule that produced them. Every number above comes
from it.
