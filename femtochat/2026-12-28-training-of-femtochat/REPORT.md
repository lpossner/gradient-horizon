# femtochat: Training the toy GPT on TinyStories

The implementation post's payoff run: `model.py`'s toy GPT trained on
TinyStories with the word-level tokenizer, to show that the hand-written
implementation actually learns. This file records the run and the samples it
produced — the samples otherwise exist only in gitignored `output/logs/`.
`output/figures/loss.png` was drawn from this run's events until 2026-12-30,
when it was repointed at `scaling-620k`, the curve the scaling post publishes.

This is the step *before* subword tokenization: word-level now, `tiktoken` BPE
next, a hand-trained BPE later. Each of those needs a working training loop to
measure against, and this is it.

## The run

```bash
cd ~/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/train.py
```

The command takes no flags: `train.py`'s `--config` defaults to `baseline`, and
every other setting for this run is a constant at the top of the file.

Locally on an M1 Mac via PyTorch MPS. The corpus is the full TinyStories train
and validation splits (200,000 stories each), tokenized once into
`input/tinystories-dataset/{train,val}.bin` (uint16) and memmapped on every
later run.

| Quantity | Value |
|---|---|
| Vocabulary size | **1000** (999 words + `<unk>`) |
| Train tokens | **42,810,972** |
| Val tokens | **4,534,219** |
| Steps | 10,000 |
| Final `train/loss` (step 9999) | **3.8977** |
| Final `val/loss` (step 9999) | **3.8075** |
| Last logged `train/loss` (step 9975) | 3.8693 |
| Last logged `val/loss` (step 9975) | 3.8108 |
| Logged span, steps 0–9975 | **537 s** (8 min 57 s) |
| Epochs covered | **1.914** (8192 tokens/step ÷ 42,810,972 = 5225.9 steps/epoch) |

Figures for steps 9999 come from the run's printed summary; the intermediate
rows, and the span, are read from the TensorBoard events, which log every 25
steps and so stop at 9975. The full 10,000-step run is slightly longer than
537 s.

Loss starts at 6.9046 — essentially `ln 1000 = 6.9078`, the uniform-distribution
value a freshly initialized model sits at — and falls to 3.8977 train / 3.8075
validation, a best validation loss of 3.8080 at step 9950. The curve is a steep
drop to ~3.9 over the first ~1000 steps and then a long plateau, which is what a
model this small (`emb_dim=8`, 4 layers, 2 heads) does: it converges early and
then has nowhere left to go.

`val/loss` sits *below* `train/loss` for the whole plateau. That is how the two
are measured, not a generalization result: `train/loss` is one freshly sampled
batch with dropout active, `val/loss` a single fixed batch evaluated in
`eval()` mode with dropout off. So there is no overfitting signal here.

## The four runs of the ablation

The ablation's four runs, all 10,000 steps on the same corpus, one setting changed
per run against `baseline`. `make_figures.py --ablation` draws all four validation
curves to `output/figures/ablation.png`; `loss.png` is a single run alone.

| label | vocabulary | dim/heads/layers | parameters | val/loss |
|---|---|---|---|---|
| `baseline` | 1000 | 8/2/4 | 12,528 | 3.8075 |
| `vocab` | 4000 | 8/2/4 | 36,528 | 4.1814 |
| `params` | 1000 | 128/8/6 | 1,334,272 | 1.9338 |
| `both` | 4000 | 128/8/6 | 1,718,272 | 2.0918 |

Capacity alone buys 1.87 nats at a fixed vocabulary (3.8075 → 1.9338). Vocabulary
alone makes the loss worse (3.8075 → 4.1814), and mostly because the unit moves
underneath it. The n-gram count table goes 2.3416 → 2.6381 as V goes 1000 → 4000
with nothing trained at all
(`femtochat/2026-12-24-the-n-gram-baseline/REPORT.md`). Both together land worse
than `params` alone, 2.0918 against 1.9338, so the 3,000 extra embedding rows do
not earn their parameters at this size.

Those n-gram figures score only the first 40,000 validation tokens, which is not
the split `get_batch` samples from; over the whole 4,534,219-token split the
V=1000 table reads 2.5819 instead of 2.3416. The correction moves every margin
below in the transformer's favour, so the comparisons here use the full-split
number.

## The four scaling runs

Derived in `2027-01-03-scaling-and-training-the-first-iteration-of-femtochat/REPORT.md`, which
holds the derivation and each run's prediction. Listed here because this file is
the run record for everything `train.py` produces.

| label | vocab | parameters | tokens | corpus | val/loss | vs count table |
|---|---|---|---|---|---|---|
| `params` | 1000 | 1,334,272 | 81,920,000 | 200k | 1.9338 | +0.648 |
| `scaling-v1000` | 1000 | 2,886,144 | 58,466,304 | 200k | 1.8594 | +0.723 |
| `scaling-v4000` | 4000 | 3,462,144 | 58,466,304 | 200k | 1.9858 | +0.987 |
| `scaling-530k` | 1000 | 5,817,600 | 113,451,008 | 530k | 1.7068 | +0.875 |
| `scaling-620k` | 1000 | 6,607,360 | 132,145,152 | 620k | **1.7120** | **+0.790** |

Every `val/loss` above is one fixed 8,192-token batch, drawn once before the
loop — the same 64 windows every time, since the seed precedes the draw — except
`scaling-620k`, which is `eval_full_val.py`'s score over all 4,534,219 val
tokens, 1.7120 against 1.6736 from the batch. The batch reads 0.038 low on the
only run measured both ways, so the rows above it are about that optimistic; the
run-to-run differences are unaffected.

The count table is the full-validation-split number for the run's own
vocabulary, fitted on that corpus: 2.5819 for the 200,000-story split, 2.5820
for a 42,810,972-token fit on the 530,000-story one, 2.5017 for the 620,000-story
split fitted on all 132,335,666 of its tokens, 2.9731 at V=4000. **The
`vs count table` column
does not rank these runs the way `val/loss` does, and must not be read across
vocabularies** — `scaling-v4000` has the worst loss here and the best margin,
because the V=4000 table sits 0.39 nats higher for reasons of tokenization
rather than model quality. See `2026-12-24-the-n-gram-baseline/REPORT.md`.

Each of these runs needs its own input directory, or `prepare()` rebuilds the
V=1000 bins in place and every run above stops being reproducible:

```bash
FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v4000" \
  femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/train.py --config scaling-v4000

FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v1000-530k" FEMTOCHAT_MAX_STORIES=530000 \
  femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/train.py --config scaling-530k

FEMTOCHAT_INPUT_DIR="$PWD/femtochat/input/v1000-620k" FEMTOCHAT_MAX_STORIES=620000 \
  femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/train.py --config scaling-620k
```

`scaling-530k` reads a corpus built from 530,000 stories, 25% of the TinyStories
train split, tokenized into its own `vocab.json`. Its top-1000 word list shares
995 words with the 200,000-story corpus's, so the two are near-identical
vocabularies rather than the same one — which is why its loss is comparable to
the runs above, and why the V=4000 run's is not.

## Samples

Printed from the fixed prompt `Once upon a time` (temperature 0.8, top-k 40)
every 2,000 steps. Each sample is the 4 prompt tokens plus 100 generated ones,
104 decoded tokens in all. Quoted verbatim, `<unk>` included.

**After step 0** — 0 of 104 tokens are `<unk>`. The untrained model emits the
marginal distribution: real words, no order.

```
once upon a time teeth cave out chair girl chair girl believe best red heart teeth won won such of such holding animal without wait man looked having loud cold patient excited buy work filled holding sky wind hear moved follow mary about he or pink us able food turn pile problem mum forget mittens but agreed love found move pictures far rex would late girl bottle forgot work fast pink their love woke or high where friendly children moved ladder name paper red care ll cut throw threw realized fence fly field family us frog onto throw other birthday late best best about
```

**After step 2000** — 18 of 104 tokens are `<unk>`. The shape of a TinyStories
sentence is there: `once upon a time there was a little …`, a named character,
`one day,`, quoted dialogue, a closing beat.

```
once upon a time, the <unk> and they ran out the girl named lily ran out. they <unk>, you can you can the bird <unk> and the <unk> and <unk> for it and <unk>." she said, lily was a new room. they said,," <unk> for his <unk>. i want to find to share the <unk> <unk> and looked by, she took a new <unk> and <unk> and <unk>. he had <unk>. they <unk> and <unk>. she were a big boy was playing. he loved to <unk> and <unk>
```

**After step 8000** — 10 of 104 tokens are `<unk>`. Sentence structure and story
beats (`she was so happy`, `the end`, `they loved to`) are intact; the content
words are mostly gone.

```
once upon a time, one day, she was proud them. one day, it and saw a big <unk>! she was so happy the <unk> and <unk>, she was a time, â€ they was scared. he was a little girl named timmy ran at its friend and had <unk> in his mom, she was a time, <unk>. timmy did to the grass and <unk>. one day, the <unk>. she was very <unk> was sad. they was very lot of <unk>." they loved to <unk>. it was
```

Across the five samples the `<unk>` count runs 0 → 18 → 13 → 16 → 10. It does not
fall as loss falls, and it is not meant to: see below.

## `<unk>` is the expected result, not a bug

The vocabulary is capped at 1000 words while the corpus uses more than 4,000 —
the `v4000` root built for the capacity ablation still leaves 0.87% of train
tokens as `<unk>` — so **7.61% of train tokens and 7.67% of validation tokens
encode to `<unk>`**. That makes it the second most frequent token in both splits,
just behind `.` at 8.16%, and ahead of `the` at 4.48%.

So the samples are not readable prose, and they were not tuned to look better
than they are. What they show is the honest result of this design: the model
learns English *syntax* and story *shape* from a 128-token window, but the
word-level vocabulary spends its budget on the ~999 most common words and throws
away the rest. In the roughly one context in thirteen where the true word was
dropped, emitting `<unk>` is the cheapest way to reduce cross-entropy, which is
why it appears at all in the later samples and why its count wanders rather than
trending down.

That is precisely why a later post in the arc replaces this tokenizer with BPE.
The post that follows this one does not: it derives the model's size from a
compute budget, and keeps the word-level tokenizer to do it.

## Provenance

These numbers come from the run logged at `output/logs/train-vocab1000.log`, and
from the TensorBoard events under `output/tensorboard/baseline/`. Both are
gitignored.

The other three runs were spawned by `sweep.py`, which runs each as its own
`train.py --config <label>`, and they are recorded in gitignored logs too:
`output/logs/sweep-20261223-000841.log` holds `vocab` and the start of `params`,
and `output/logs/sweep-resume-20261223-103803.log` holds `params` from its restart
through the end of `both`. `params` was interrupted early in its first attempt,
whose orphaned events are in `output/killed-runs/`; the run the table quotes is the
one the resume log ends at step 9999.

An earlier payoff run — 2026-12-21, at a 512-word vocabulary, reported here
before the vocabulary/capacity ablation re-ran `baseline` at V=1000 on
2026-12-22 — is no longer reproducible: its event files were replaced, so
`make_figures.py` cannot regenerate its curve. Its log survives at
`output/logs/train-200k-10000.log`. That run reached 3.5096 train / 3.4451
validation, lower than the numbers above, because a smaller vocabulary makes each
prediction an easier choice among fewer options.

## Reproducing the figure

```bash
femtochat/.venv/bin/python femtochat/2026-12-28-training-of-femtochat/make_figures.py
bash tools/sync_kaggle.sh figures
```

`make_figures.py` reads `output/tensorboard/`, where this run's events sit under
`baseline/` (400 points per tag, steps 0–9975 every 25). With no flags it draws
`loss.png` from the `scaling-620k` run and `ablation.png` across all four; `--run
<label>` and `--ablation` select them individually.

`train.py` writes every run into `output/tensorboard/<config>/` and
`SummaryWriter` appends rather than overwrites, so each of those directories
holds one run at a time by construction: `make_figures.py` refuses to plot a
directory holding two, since it would merge them into a single curve whose steps
repeat and run backwards.
