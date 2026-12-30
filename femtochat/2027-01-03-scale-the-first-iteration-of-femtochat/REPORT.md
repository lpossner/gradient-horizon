# femtochat: what an hour of MPS compute is worth

A compute budget in FLOPs is not a wall-clock budget, so before anything can be
derived from a time goal, the machine has to be measured. This file records that
measurement and the fit it produces, the derivation built on it, and the runs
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

**4. The vocabulary comparison is confounded, and the law behind it does not
apply.** V=1000 won by 0.1264 nats, but 7.61% of its tokens encode as `<unk>`, so
part of that margin is information the tokenizer discarded rather than anything
the model learned — and neither nats/token nor bits per byte can separate the
two. Separately, the vocabulary law is fitted on BPE tokenizers from V=4K to
96K, and a word-level tokenizer gives it no compression mechanism to act on: V
changes how many tokens become `<unk>` and never how many tokens there are. It
was not the right instrument here, and this run does not test it.

**5. The corpus binds before the budget does.** One hour wanted 58.5M tokens from
a 42.8M corpus, so the run trained **1.37 epochs**. The single-epoch ceiling is
37.9 minutes. A longer run needs more text, not a longer clock.

**6. Word-level tokenization makes the vocabulary comparison clean, and BPE will
undo that.** Both vocabularies produce exactly 42,810,972 train and 4,534,219
validation tokens, so bits per byte ranks them identically to nats/token and no
conversion is needed. A subword tokenizer reintroduces the moving denominator.

**7. The derived size was never tested.** `N = 2.92M` came from the laws and was
never compared against a 1.5M or 5M config running the same hour. `scaling-530k`
is a larger run of the same derivation, not that experiment — it changes the
corpus as well as the size, so nothing in it isolates `N`. A controlled sweep at
fixed compute remains the cheapest untried experiment here.

**8. One hour buys an honest run on this machine.** 2.9M parameters, 58.5M tokens,
58–61 minutes, one command. Anything larger should be assumed to need a different
machine until the same three steps are repeated on it.

**9. The margin over the count table grows, and the run was data-limited.**
Beating the n-gram table by 0.648 → 0.723 → 0.875 nats as the models grow is the
one comparison with no scale term in it. The 620,000-story run's 0.790 is not a
fourth step in that sequence: it is measured against a bar fitted on its whole
132.3M tokens, where the three above are measured against the 42.8M cap — the
same comparison, against the strongest table the project has. And the 5.8M run
was still improving when its steps ran out, on a corpus it had already seen once
— so the next gain is more text, not a wider model.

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

**The derivations above are kept as the record of what was run, not as an
endorsement of the law's use here.** Two things undermine it. Its mechanism is
compression — a larger BPE vocabulary turns the same text into fewer tokens —
and a word-level tokenizer has no such mechanism, so the trade-off being
optimized does not exist in this setting; γ = 0.83 was fitted on a family of
tokenizers this one is not in. And the run it "predicted" is confounded, because
the V=1000 arm is predicting a stream with 7.61% of its tokens erased. The
direction it called was already known from the ablation, which had found V=1000
ahead of V=4000 at 1,334,272 parameters, so agreement here is not a test. See
insight 4.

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
| Parameters | 2,886,144 | 3,462,144 |
| Final train loss | 2.0272 | 2.1751 |
| **Final val loss** | **1.8594** | **1.9858** |
| Best val loss | 1.8590 (step 7000) | 1.9858 (step 7136) |
| Wall clock | 58.0 min | 61.3 min |
| Predicted wall clock | 59.6 min | 65.0 min |
| Compute | 9.99e14 FLOPs | 1.20e15 FLOPs |

**V=1000 won, by 0.1264 nats**, and the gap narrowed over the run rather than
widening (0.190 → 0.154 → 0.152 → 0.126 at steps 2000, 3750, 4000 and 6000).
The vocabulary law called that direction, but it is not evidence for the law:
its mechanism is absent at word level, the comparison is confounded by `<unk>`,
and the ablation had already found the same direction at 1,334,272 parameters.
See insight 4.

For reference: the n-gram count table scores **2.5819** at V=1000 over the whole
validation split (2.3416 if scored on only its first 40,000 tokens, which is the
figure the n-gram post publishes and is not what `get_batch` samples from), and
the earlier 1,334,272-parameter run finishes at 1.9338. This run beats the count
table by **0.723** nats and the smaller transformer by 0.074.

### Bits per byte cannot correct this comparison

Bits per byte is the usual fix when comparing losses across vocabularies, because
a larger BPE vocabulary turns the same text into fewer tokens and the denominator
moves. **It does not move here.** A word-level tokenizer splits identically at any
vocabulary, which this project measured directly: both roots hold 42,810,972 train
and 4,534,219 validation tokens. The text is the same, so the byte count is the
same, and bits per byte is `loss × tokens / bytes` with both factors fixed. It
therefore ranks the two runs exactly as nats/token does.

**That is a limit of the metric, not evidence that the comparison is clean.** A
word-level vocabulary leaves the token count alone but changes how much of the
text survives it: at V=1000, 7.61% of train tokens encode as `<unk>`, so the
model is predicting a lossy stream. Collapsing every rare word onto a single
symbol is an easier next-token problem than telling those words apart, and it is
easier by an amount neither nats/token nor bits per byte can see, both being
per-token measures of a token count that does not move.

So the 0.1264 nats above is part model and part information the tokenizer
discarded before the model saw it, and these two runs cannot separate the two.
The arc design had pencilled in a section to compute bits per byte and re-read
the verdicts in it; that section is unnecessary because the conversion cannot
reach this confound, not because there is nothing to correct. A later post's BPE
tokenizer does not reach it either — that moves the denominator, which is a
third thing again.

### What the runs cost against what was predicted

Both finished faster than the fit predicted, and the V=4000 run more so:

| | params | measured s/step | predicted |
|---|---|---|---|
| V=1000 | 2,886,144 | 0.4877 | 0.501 |
| V=4000 | 3,462,144 | 0.5150 | 0.546 |

The two runs differ only in embedding size, which is an axis the throughput sweep
never varied. The fit says the 20% parameter increase should cost 8.9% more per
step; it cost 5.6%. The fit over-predicts the wider-embedding penalty by about
half, which is the residual-structure problem showing up where it matters, since
the embedding table *is* the difference between these two runs.

Both land inside the ±10% the measurement advertised, V=4000 at the edge of it.

### The corpus was not damaged

`shasum -a 256` over `input/tinystories-dataset/*.bin` is identical before and
after both runs. The V=4000 run printed `Using cached bins in
.../input/v4000/tinystories-dataset` and never touched the V=1000 corpus that the
four published ablation runs are measured on.

## The next size up

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v1000-530k" FEMTOCHAT_MAX_STORIES=530000 \
  femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/train.py \
  --config scaling-530k
```

Both overrides are load-bearing. The corpus is 25% of the TinyStories train
split, and building it changes `meta.json`, so `prepare()` would rebuild the
V=1000 bins in place and the four ablation runs would stop being reproducible.
It gets its own directory, as V=4000 did.

This one inverts the derivation. The first two runs were given an hour and asked
for a size; this one fixes the model's width at `d=256` and the corpus at 530,000
stories, so both the depth and the clock fall out:

| Quantity | Value |
|---|---|
| Stories | 530,000 (25.0%) |
| Tokens, one epoch | 113,312,648 |
| Steps at 8,192 | 13,849 |
| Shape | `d=256, L=7, n_heads=4, V=1000` |
| Parameters | **5,817,600** |
| Tokens per parameter | 19.48 |
| Predicted wall clock | 2.68 h |
| **Actual wall clock** | **2.79 h** (+4.2%) |
| Final val loss | **1.7068** |

Generation follows from the two fixed choices rather than preceding them. At
`d=256` the Chinchilla target of 5,672,454 parameters is met by `L=7` and by
nothing else nearby: `L=6` is 11.4% under and `L=8` 16.5% over. And with the
corpus setting `D` and the shape setting `N`, the ratio lands at 19.48 rather
than 20 — the two cannot both be hit exactly at integer depth, and 19.48 is
close enough not to distort the shape for.

The shape is the shortest extrapolation of the three runs: `d=256` is a width
the throughput sweep timed, and `head_dim=64` is inside the 24–64 range it
covered. Only the depth is new. The fit predicted 2.68 h and the run took 2.79,
which is the third time it has landed within about 5%.

### The margin over the count table grows

The n-gram table is the one comparator that does not depend on which transformer
read the corpus. It does depend on how much text it was fitted on, and the
earlier claim here that it did not move was an artifact of a shared cap: every
fit above is limited to 42,810,972 tokens, the 200,000-story corpus's whole train
split, which is exactly why 2.5819 and 2.5820 agree. They are one table read
twice, not one corpus scoring like another.

Fitted on all 132,335,666 tokens of the 620,000-story corpus, uncapped, the same
table reads **2.5017** at order 4, and its tuned `lam` rises from 0.700 to 0.850
— more counts, less need to back off onto lower orders:

```bash
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v1000-620k" femtochat/.venv/bin/python \
  femtochat/2026-12-24-the-n-gram-baseline/ngram.py --order 4 --sweep
```

| order | lam | cross-entropy | perplexity |
|---|---|---|---|
| 1 | 1.000 | 5.0933 | 162.9 |
| 2 | 0.999 | 3.3572 | 28.7 |
| 3 | 0.950 | 2.7550 | 15.7 |
| 4 | 0.850 | 2.5017 | 12.2 |

So each run is ranked against its own corpus's table, and the bars are not all
the same number:

| run | parameters | corpus | bar | val/loss | margin |
|---|---|---|---|---|---|
| `baseline` | 12,528 | 200k | 2.5819 | 3.8075 | **−1.226** |
| `params` | 1,334,272 | 200k | 2.5819 | 1.9338 | +0.648 |
| `scaling-v1000` | 2,886,144 | 200k | 2.5819 | 1.8594 | +0.723 |
| **`scaling-530k`** | **5,817,600** | **530k** | 2.5820 | **1.7068** | **+0.875** |

The margin grows monotonically. The point is not that the loss fell — 4.4× the
parameters and 2.65× the tokens make that unsurprising — but that the
transformer is pulling *away* from a count table fitted on the same text, which
is the comparison that has no scale term in it. The 12,528-parameter model
*loses* to that table by 1.23 nats, which is the honest reason the baseline
needed scaling at all.

### The run was data-limited, not capacity-limited

Improvement per 1,000 steps ran 0.062 over steps 9,000–12,000, then 0.019 over
12,000–13,848. It was still falling when the cosine decay reached `min_lr`, and
one epoch is all 530,000 stories contain. A longer run on this corpus would have
to repeat data, and the next real gain is more text rather than a wider model.
That is the first evidence in this project about which side of the Chinchilla
trade-off binds, and it says the 20-token ratio was not badly wrong.

### The corpus was not damaged

`input/tinystories-dataset/meta.json` still reads `max_stories: 200000` after
the run, and the build wrote to `input/v1000-530k/`. The 530,000-story
vocabulary shares 995 of its 1,000 words with the 200,000-story one; the five
that differ (`chocolate`, `fixed`, `rex`, `smooth`, `splash` out, `grab`,
`mind`, `peter`, `shy`, `village` in) are why the two corpora are
near-identical rather than identical, and why this run's loss is comparable to
the runs above while `scaling-v4000`'s is not.

## The run this post ends on

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v1000-620k" FEMTOCHAT_MAX_STORIES=620000 \
  femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/train.py \
  --config scaling-620k
```

Three hours buys 6,172,719 parameters at `d=280, L=6`, whose `head_dim` of 70 is
outside the 24–64 range the throughput sweep timed. The nearest shape inside it
is `d=256, L=8`, 6,607,360 parameters: 7.0% over the target, `head_dim=64` as
measured, and again only the depth is new to the fit.

| Quantity | Value |
|---|---|
| Stories | 620,000 (29.2%) |
| Tokens, one epoch | 132,335,666 |
| Steps at 8,192 | 16,131 |
| Shape | `d=256, L=8, n_heads=4, V=1000` |
| Parameters | **6,607,360** |
| Tokens trained | **132,145,152** |
| Tokens per parameter | 20.00 |
| Predicted wall clock | 3.32 h |
| **Actual wall clock** | **3.69 h** (+11%) |
| **Final val loss** | **1.7120** |

132,145,152 of the 132,335,666 tokens an epoch holds is 99.9% of a single pass,
so the slice is sized right and no story repeats. Tokens per parameter lands at
20.00 here rather than the 19.48 of the 530,000-story run, because this time the
token count was the target and the corpus was picked to cover it.

That loss is not the training loop's. `train.py` scores one fixed 8,192-token
batch, drawn once before the loop, and prints **1.6736**; the whole
4,534,219-token split reads **1.7120** with a standard error of 0.0009
(`eval_full_val.py --run scaling-620k`, whose log is
`output/logs/eval-620k-fullval.log`). Since the seed precedes the draw, every run
in this file scored the same 64 windows, so run-to-run differences survive that
offset — but each run's absolute number is about 0.04 nats optimistic, and this
is the only one measured both ways: the batch reads 0.038 lower than the split,
which is 1.8× the 0.0208 the batch's own standard error allows.

### The fit is 11% low at this size

The run averaged 0.8231 s/step where the fit says 0.7396, and the shortfall is
not thermal: throughput *improves* over a long run, the last ten of the 250-step
windows running 6.0% faster than the first ten. The 530,000-story run drifted
4.9% the same way. The two one-hour runs came in 2% and 5% *under* the fit and
this one 11% over, so what the fit is worth near 6.6M parameters is the open
question — every later budget in this project is derived from it.

### The margin over the count table

`v1000-620k`'s `val.bin` is byte-identical to `v1000-530k`'s, so the two runs are
scored on the same tokens. They are not scored against the same bar: the
530,000-story run's is the capped fit, this one's is the fit on all 132,335,666
tokens of its own corpus.

| run | parameters | corpus | bar | bar fitted on | val/loss | margin |
|---|---|---|---|---|---|---|
| `scaling-530k` | 5,817,600 | 530k | 2.5820 | 42,810,972 | 1.7068 | +0.875 |
| **`scaling-620k`** | **6,607,360** | **620k** | **2.5017** | **132,335,666** | **1.7120** | **+0.790** |

### The corpus was not damaged

`input/tinystories-dataset/meta.json` still reads `max_stories: 200000` after the
run; the build wrote to `input/v1000-620k/`.

## Provenance

The event files are gitignored. `throughput.json` is tracked and holds the fit,
the twenty allocations and the schedule behind them; `derive_scaling.py` reads
the fit from it and nothing else. Every number above comes from those two.
