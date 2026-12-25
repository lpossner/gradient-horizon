# The Implementation of Femtochat Post — Skeleton and Plan

**Goal:** Post 2 of the blog arc, "Implementation of Femtochat". The skeleton the
author writes the prose from, and the checks that every figure, link and number
the post cites resolves.

**Architecture:** No build tasks. Everything post 2 discusses already exists —
`model.py`, `train.py`, `sample.py`, `sweep.py`, `make_figures.py` and a tracked
`REPORT.md` in `femtochat/2026-12-27-implementation-of-femtochat/`, the folder
already renamed off its `xxxx-xx-xx` prefix, and `loss.png` and `ablation.png`
already synced into `assets/img/femtochat/2026-12-27-implementation-of-femtochat/`.
The arc's mechanical changes for post 2 were executed by post 1's plan. What
remains is the prose, which the author writes, and one verification pass.

**Spec:** `docs/specs/2026-12-24-blog-arc-design.md` §"Post 2 — Implementation of
Femtochat". That document says posts 2–4 await their own plans. This is post 2's.

## Global Constraints

- **The prose is the author's.** Nothing in this plan writes post content, and no
  `_posts/` body is produced here.
- **`{% include_source %}` no longer exists.** It was deleted in `ae13c59`
  (2026-12-24 19:33, "Remove the unused include_source plugin") because it inlines
  a whole file and post 1 quotes two methods and links the file instead. The arc
  design's §"Post 2" still instructs post 2 to inline `model.py` and `train.py`
  with it. **That instruction is stale and this plan supersedes it.** Post 1
  (`_posts/2026-12-24-the-n-gram-baseline.md`) is the precedent after the removal:
  quote the excerpts in fenced `python` blocks, and link the whole file once at the
  bottom as a reference-style link.
- **The post file already exists and is hidden, not published.**
  `_posts/2026-12-27-implementation-of-femtochat.md` carries front matter and an
  empty body. Its date is in the future, Jekyll's `future: false` is the default
  and `_config.yml` does not override it, so no empty page is served. The author's
  body replaces the stub; the date stays 2026-12-27 only for as long as that is
  still true at publish time.
- **`ablation.png` is post 3's subject.** Both PNGs sit in post 2's asset
  directory, but post 2 shows `loss.png` alone. Post 3 references
  `/assets/img/femtochat/2026-12-27-implementation-of-femtochat/ablation.png`
  directly.
- **Every number comes from `REPORT.md`, verbatim.** It is tracked, it is the
  run's record, and the gitignored `output/logs/` and `output/tensorboard/` are
  not citable.
- **No tests, no CI beyond deploy.** Verification is running the real command.

## What is already in place

| The post needs | Where it is |
|---|---|
| The model | `femtochat/2026-12-27-implementation-of-femtochat/model.py`, 238 lines |
| The training loop | `train.py`, 301 lines, plus `sample.py`, 83 |
| The run's numbers and samples | `REPORT.md`, 168 lines, tracked |
| The loss curve | `output/figures/loss.png` and its asset copy |
| The tokenizer the post links | `femtochat/2026-12-23-tinystories/tokenizer.py`, linked from the TinyStories post as `tokenizer-source` |

## The post skeleton

Front matter. The stub already carries `title: "Implementation of Femtochat"`,
`date: 2026-12-27`, `categories: []`, `tags: []`, `mermaid: true`, `math: true`.
`description` is empty and is the author's. Post 1's is one sentence naming the
subject and the comparison; the natural shape here is the hand-written toy GPT
and what its first run did.

Section headings follow the house style of the four published posts —
`## Introduction`, sentence-case headings, `## Closing and next steps` — and the
sections below are the arc design's §"Post 2" structure, made concrete.

### 1. Introduction

The architecture post described the model; this one trains it. The same classical
GPT-2 architecture at its smallest real instance, so every line can be read. State
what the post delivers and what it turns out to show, because the result is not a
win: the toy GPT loses to the count table post 1 built.

### 2. The tokenizer

A 1,000-word vocabulary with `<unk>` as its one special, built from the 22,943
word types of TinyStories. This section is a pointer, not a re-derivation. The
TinyStories post introduced the tokenizer and inlines its `build` method, so link
`tokenizer.py` there rather than repeating it. What this section adds is the one
number the rest of the post depends on, that 7.61% of train tokens encode to
`<unk>`, which §7 explains.

### 3. The model

`model.py` is 238 lines and four of them carry a decision a reader could not guess.
Quote those four; name the rest in a sentence each.

| Piece | Excerpt to quote | Why it earns the space |
|---|---|---|
| The head split | `MultiHeadAttention.forward`, the `reshape` to `[B, T, H, C/H]` and the `transpose` to `[B, H, T, C/H]`, then the merge back | The `dim_out % num_heads == 0` assertion and the whole `head_dim` idea become visible only here |
| The causal mask | `torch.triu(..., diagonal=1)` and `masked_fill(causal_mask, float("-inf"))` | The mask is applied *before* the softmax, as `-inf` rather than `0`, which is what makes a future position get exactly zero attention weight |
| The pre-norm block | `TransformerBlock.forward`, the two lines `x = x + self.drop_attn(self.attn(self.norm_attn(x)))` and its feed-forward twin | The norm sits inside the residual, and there are two adds per block, which the architecture post's block diagram already shows |
| Weight tying | `self.out_head.weight = self.tok_emb.weight`, together with `_init_weights`'s early `if module is self.out_head: return` | One matrix read twice, from the input side and the output side. The guard is the subtle half: `apply` visits the tied module and would otherwise re-randomize the embeddings |

A sentence each, no code. `GPTConfig`, the seven knobs. `LayerNorm`, mean and
variance over the last axis then a learned scale and shift, written out rather than
`nn.LayerNorm`. `GELU`, the `tanh` approximation of the error function. `FeedForward`,
a 4× expansion and a projection back.

Close the section on the file's two smaller facts. The `__main__` block is a
smoke test that builds a 2×16 batch through a deliberately tiny config and prints
the three shapes, so the file runs on its own. And the residual-scale init,
`1 / sqrt(2 * n_layers)` applied to `out_proj` and `fc_out`, is the one
initialization decision in the file that is not the 0.02 normal everything else
gets. The roadmap records this file as a self-contained classical GPT-2 for
reading — bias on, dropout 0.1, unconditional residual-scale init — so that last
one is fair game as a fifth quoted piece if the section reads light without it.

Link at the bottom, in post 1's style:

```
[model-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-27-implementation-of-femtochat/model.py
```

### 4. The training loop

`train.py` is 301 lines, so it gets the same treatment. The arc design's list is
"constants at the top, the bins cache, the memmap, the loop, periodic sampling".

| Piece | Excerpt to quote | Why |
|---|---|---|
| The constants | `CONFIGS` and the block below it — `STEPS`, `BATCH_SIZE`, `LR`, `CTX_LEN`, `PROMPT` | The run is defined here. `--config` defaults to `baseline`, and `baseline` is the run this post reports; the other three configs are post 3's |
| The corpus, once | `prepare`'s cache check and the `uint16` write, or a trimmed core of it | 200,000 stories are tokenized once into two `.bin` files and memmapped on every later run, which is why a 10,000-step run takes minutes rather than hours |
| The memmap and the batch | `load_tokens` and `get_batch` | The next-token shift is the whole training objective: `x` is a window and `y` is the same window moved one position, so the model is never told what it is predicting, only asked to predict it |
| The schedule | `get_lr` | Linear warmup to `LR` over 100 steps, then cosine decay. The comment says why: starting at the full rate spikes the loss early |
| The loop | `train`'s step body | Forward, `cross_entropy` on the flattened logits, backward, clip, step, and a log every 25 steps into `output/tensorboard/<config>/` |
| Sampling | `sample.py`'s `sample_now` | Called every 2,000 steps from inside the loop, which is what produces §6. `generate` re-runs a full forward pass per token — the naive path post 4's KV cache replaces, worth one forward-looking sentence |

`sample.py` is a separate file the loop imports, so it needs naming rather than
burying. Its module docstring calls it "the other half of a training run".

### 5. The run

`REPORT.md`'s table, verbatim, and `loss.png`.

Lead with the single most legible number in the run. Loss starts at **6.9046**,
essentially $\ln 1000 = 6.9078$, the uniform-distribution value a freshly
initialized model sits at, and falls to 3.8977 train / 3.8075 validation. That
first number is a check that the wiring is right, not a result.

| Quantity | Value |
|---|---|
| Vocabulary size | 1,000 (999 words + `<unk>`) |
| Train tokens | 42,810,972 |
| Val tokens | 4,534,219 |
| Steps | 10,000 |
| Final train loss (step 9999) | 3.8977 |
| Final val loss (step 9999) | 3.8075 |
| Best val loss | 3.8080, at step 9950 |
| Logged span, steps 0–9975 | 537 s (8 min 57 s) |
| Epochs covered | 1.914 |

The curve is a steep drop to ~3.9 over the first ~1,000 steps and then a long
plateau. `val/loss` sits *below* `train/loss` for the whole plateau, which is how
the two are measured rather than a generalization result: `train/loss` is one
freshly sampled batch with dropout active, `val/loss` a fixed batch in `eval()`
mode with dropout off. Say so where the figure appears, because it is the first
thing a reader will misread.

### 6. The samples

The three samples `REPORT.md` quotes, from the fixed prompt `Once upon a time` at
temperature 0.8 and top-k 40, printed every 2,000 steps.

- After step 0, 0 of 104 tokens are `<unk>`. The untrained model emits the marginal
  distribution — real words, no order.
- After step 2,000, 18 of 104. `once upon a time there was a little …`, a named
  character, `one day,`, quoted dialogue, a closing beat.
- After step 8,000, 10 of 104. Sentence structure and story beats intact, the
  content words mostly gone.

Across the five samples the `<unk>` count runs 0 → 18 → 13 → 16 → 10 and does not
fall as loss falls. Quoting all three in full or trimming them is the author's
call; `REPORT.md` holds them verbatim and untuned.

### 7. `<unk>` is the expected result, not a bug

`REPORT.md`'s section, condensed. The vocabulary is capped at 1,000 words while the
corpus uses more than 4,000, so **7.61% of train tokens and 7.67% of validation
tokens encode to `<unk>`**. That makes it the second most frequent token in both
splits, behind `.` at 8.16% and ahead of `the` at 4.48%.

The model learns English syntax and story shape from a 128-token window but the
word-level vocabulary spends its budget on the ~999 most common words. In the
roughly one context in thirteen where the true word was dropped, emitting `<unk>`
is the cheapest way to reduce cross-entropy. This is why the count wanders instead
of trending down. State plainly that the samples were not tuned to look better than
they are, since that is the honest reading of the design and it sets up post 3.

### 8. It loses to a count table, and it is 3,417 tokens per parameter

The arc's hinge. Post 1's 4-gram scored 2.3416 at the same vocabulary, so the
12,528-parameter toy at 3.8075 **loses to a table of counts with no training in
it**. It wins only against the 1,334,272-parameter config, and that comparison is
post 3's.

Then the size arithmetic, which is the section's real content:
$42{,}810{,}972 / 12{,}528 = 3{,}417$ tokens per parameter, against Chinchilla's
20:1. Read the plateau of §5 as what a starved model looks like rather than what a
converged one looks like, which is the reading that makes the next post's question
worth asking.

Close by naming the two candidates the arc hands forward. The architecture is
classical GPT-2 with learned absolute positions, so RoPE is the first structural
change to try, and the architecture post already promised modern variants later.
And the tokens-per-parameter ratio read in the other direction is the deliberate
over-training a chat model wants.

### 9. Closing and next steps

Post 1's closing asked whether the toy is losing because it is badly built or badly
sized. This post cannot separate the two, so it hands both forward: is the model
wrong, or is it just small? Post 3 answers with Chinchilla and the vocabulary
scaling law.

The arc design lists a §9 "Figures". There is no figures section here — `loss.png`
goes in §5 beside the numbers it draws, and `ablation.png` belongs to post 3. This
is a placement call, not a scope change.

## Verification

Steps 3 and 4 were **run 2026-12-25 against this skeleton, before the prose
exists.** Every number in §5, §7 and §8 traces to
`femtochat/2026-12-27-implementation-of-femtochat/REPORT.md`, the 22,943 word-type
count is confirmed at
`docs/specs/2026-12-22-vocab-and-capacity-ablation-design.md:47`, and the §3 and §4
excerpts appear verbatim in `model.py` and `train.py`. The arithmetic in §8 checks:
$42{,}810{,}972 / 12{,}528 = 3{,}417$ tokens per parameter. Steps 1, 2 and 5 are for
publish time, since the post body they verify does not exist yet.

Run these before the post is published. Each is a real command, per `CLAUDE.md`.

1. **The build and the links.** `bash tools/test.sh` builds the site and runs
   htmlproofer, which is what catches a `[model-source]` link that 404s, a
   `tokenizer-source` link that moved, and a missing `loss.png`.

2. **The figure resolves where the post points.** Post 2 references
   `/assets/img/femtochat/2026-12-27-implementation-of-femtochat/loss.png`.
   `ls assets/img/femtochat/2026-12-27-implementation-of-femtochat/` shows
   `loss.png` and `ablation.png`, so this is already true; it is listed because the
   folder was renamed once and post 3 depends on the same directory.

3. **Every number in §5 and §7 matches `REPORT.md`.** Diff the post's tables
   against `femtochat/2026-12-27-implementation-of-femtochat/REPORT.md` rather than
   against this file. A mismatch is a corrected post, not a corrected report.

4. **The quoted excerpts are the code that exists.** Post 1's precedent is that a
   quoted method is copied from the file and not paraphrased. For each excerpt,
   confirm it appears verbatim in `model.py` or `train.py`, and that the file has
   not changed since the run in `REPORT.md`.

5. **The date is still in the future when the body lands, or move it.** An empty
   body at a past date publishes an empty page, which is the defect the arc design
   exists to remove. If the post is finished after 2026-12-27, re-date it then and
   accept that the permalink `/posts/implementation-of-femtochat/` follows the
   filename, not the date.

## Out of scope

Post 3's slice — the Chinchilla and vocabulary-law derivations, the four-run
comparison, the bits-per-byte section and `ablation.png` — is its own plan. Nothing
here touches `_posts/2026-12-24-the-n-gram-baseline.md`, the arc design, or the
roadmap.
