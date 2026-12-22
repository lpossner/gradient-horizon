# femtochat: Training the toy GPT on TinyStories

The implementation post's payoff run: `model.py`'s toy GPT trained on
TinyStories with the word-level tokenizer, to show that the hand-written
implementation actually learns. The loss curve is `output/figures/loss.png`,
regenerated from the run's TensorBoard events by `make_figures.py`. This file
records the run behind that curve and the samples it produced — the samples
otherwise exist only in gitignored `output/logs/`.

This is the step *before* subword tokenization: word-level now, `tiktoken` BPE
next, a hand-trained BPE later. Each of those needs a working training loop to
measure against, and this is it.

## The run

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/train.py
```

The command takes no flags: every setting for this run is a constant at the top
of `train.py`.

Locally on an M1 Mac via PyTorch MPS. The corpus is the full TinyStories train
and validation splits (200,000 stories each), tokenized once into
`input/TinyStories/{train,val}.bin` (uint16) and memmapped on every later run.

| Quantity | Value |
|---|---|
| Vocabulary size | **512** (511 words + `<unk>`) |
| Train tokens | **42,810,972** |
| Val tokens | **4,534,219** |
| Steps | 10,000 |
| Final `train/loss` (step 9999) | **3.5096** |
| Final `val/loss` (step 9999) | **3.4451** |
| Last logged `train/loss` (step 9975) | 3.4646 |
| Last logged `val/loss` (step 9975) | 3.4463 |
| Wall clock | **487 s** (8 min 7 s), exit code 0 |
| Epochs covered | **1.914** (8192 tokens/step ÷ 42,810,972 = 5225.9 steps/epoch) |

Loss starts at 6.2380 — essentially `ln 512 = 6.2383`, the uniform-distribution
value a freshly initialized model sits at — and falls to 3.5096 train / 3.4451
validation. The curve is a steep drop to ~3.6 over the first ~1000 steps and
then a long plateau, which is what a model this small (`emb_dim=8`, 4 layers,
2 heads) does: it converges early and then has nowhere left to go.

`val/loss` sits *below* `train/loss` for the whole plateau. That is how the two
are measured, not a generalization result: `train/loss` is one freshly sampled
batch with dropout active, `val/loss` a single fixed batch evaluated in
`eval()` mode with dropout off. So there is no overfitting signal here.

## Samples

Printed from the fixed prompt `Once upon a time` (temperature 0.8, top-k 40)
every 2,000 steps. Each sample is the 4 prompt tokens plus 100 generated ones,
104 decoded tokens in all. Quoted verbatim, `<unk>` included.

**After step 0** — 0 of 104 tokens are `<unk>`. The untrained model emits the
marginal distribution: real words, no order.

```
once upon a time different dog all friends bob excited ate while best over together had okay opened another trees opened little bed lost want shouted realized off please started wants for for end dress also tired â both behind frog maybe realized everywhere joe arrived delicious small jack maybe park hear open food after food kids lots stopped cold clean fun care! bag both heard you tired fast thank being being opened brave was boat herself ate best work lot bunny then someone™ adventure excited their in long angry knew â still all girl walking walking she put daddy laughed jumped
```

**After step 2000** — 23 of 104 tokens are `<unk>`. The shape of a TinyStories
sentence is there: `once upon a time there was a little …`, a named character,
`one day,`, quoted dialogue, a closing beat.

```
once upon a time there was a little <unk>, one day, i will <unk> his room. she was <unk>.," the <unk>. <unk> and she and <unk> for <unk> him. <unk>. one day, <unk> <unk> and was <unk>. they said,," <unk> for his <unk> <unk>," <unk>, he saw the <unk> <unk> and looked for a big <unk>! she saw the <unk> and <unk>. he had a <unk>. lily was so long <unk> on a big <unk> was playing. he loved to have very happy
```

**After step 8000** — 18 of 104 tokens are `<unk>`. Sentence structure and
story beats (`she was so happy`, `the end`, `they loved to`) are intact; the
content words are mostly gone.

```
once upon a time named one day, she heard <unk> and <unk> in <unk> was a <unk>. he were <unk>! she was so happy the end to have back to make her <unk>, â€™ s okay, he did not <unk>, <unk> and a time, but <unk> in her mom said," you can do a <unk>. she was a <unk>. he saw the <unk> <unk>., the <unk>. she learned to <unk> was sad. they <unk>. there was <unk>." they loved to <unk>. it asked
```

## `<unk>` is the expected result, not a bug

The vocabulary is capped at 512 words while TinyStories uses roughly 1,500, so
**13.32% of train tokens and 13.36% of validation tokens encode to `<unk>`** —
it is the single most frequent token in both splits. The late samples run
15–23% `<unk>` and get *more* so as loss falls (0 → 23 → 15 → 19 → 18 across
the five samples), because when `<unk>` is the modal token in most contexts,
emitting it is the cheapest way to reduce cross-entropy.

So the samples are not readable prose, and they were not tuned to look better
than they are. What they show is the honest result of this design: the model
learns English *syntax* and story *shape* from a 128-token window, but the
word-level vocabulary spends its budget on the ~511 most common words and
throws away the rest. That is precisely why the next post in the arc replaces
this tokenizer with BPE.

## Reproducing the figure

```bash
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/make_figures.py
bash tools/sync_kaggle.sh figures
```

`make_figures.py` reads `output/tensorboard/`, where this run's events sit (400
points per tag, steps 0–9975 every 25). `train.py` writes every run into that
same directory and `SummaryWriter` appends rather than overwrites, so the folder
holds one run at a time by construction: `make_figures.py` refuses to plot a
directory holding two, since it would merge them into a single curve whose steps
repeat and run backwards.
