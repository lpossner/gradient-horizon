---
title: "Implementation of Femtochat"
date: 2026-12-27
categories: []
tags: []
description: ""
mermaid: true
math: true
---

## Introduction

## Attention block

An attention block consists of a multi-head-attention block and a feed-forward layer, both with dropout layer, a layer norm and a skip-connection, shown in REFERENCE TO FIGURE IN THE FIRST POST.

The dropout layer randomly sets the values of an input tensor to zero during training to mitigate overfitting. The layer norm normalizes the values of an input tensor to zero mean and and unifom variance to stabilize training. The skip-connection ensures non-vanishing gradients by letting tensors flow parallel to the other processing steps.

The multi-head-attention block ensures that token embeddings transform with repect of the given token history which is called context and the feed-forward layer makes sure that the transformer learns expressive features for each token embedding separately.

```python
def forward(self, x: Tensor) -> Tensor:
    x = x + self.drop_attn(self.attn(self.norm_attn(x)))
    x = x + self.drop_ff(self.ff(self.norm_ff(x)))
    return x
```

### Multi-head attention

We implement multi-head attention in a separate PyTorch module. The input embeddings are projected separately to `key`, `query` and `value` and then reshaped such that we split the embedding dimension into multiple heads with a smaller head dimension. The attention scores are then computed in each attention head, scaled with the inverse square root of the head dimension and causally masked such that they only attend to preceding tokens and themselves. The mask is applied to the scores before the Softmax and sets them to $-\infty$. The resulting scores are transformed using a Softmax function into attention weights, which compute a weighted sum of the `value`. The resulting embeddings in each head are then reassembled and linearly projected to the final embedding of the multi-head attention.

```python
def forward(self, x: Tensor) -> Tensor:
    batch_size, num_tokens, _ = x.shape

    # [B, T, I] -> [B, T, C] for all heads, then split into heads
    keys = self.W_key(x)
    queries = self.W_query(x)
    values = self.W_value(x)
    # [B, T, C] -> [B, T, H, C/H], with C/H = head_dim
    keys = keys.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
    queries = queries.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
    values = values.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
    # [B, T, H, C/H] -> [B, H, T, C/H]
    keys = keys.transpose(1, 2)
    queries = queries.transpose(1, 2)
    values = values.transpose(1, 2)

    # Scaled dot-product attention with a causal mask: [B, H, T, T]
    attn_scores = (queries @ keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
    causal_mask = torch.triu(
        torch.ones(num_tokens, num_tokens, dtype=torch.bool, device=x.device),
        diagonal=1,
    )
    attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))
    attn_weights = self.dropout(torch.softmax(attn_scores, dim=-1))

    # [B, H, T, T] @ [B, H, T, C/H] -> [B, T, H, C/H] -> [B, T, C]
    out_embeds = (attn_weights @ values).transpose(1, 2)
    out_embeds = out_embeds.reshape(batch_size, num_tokens, self.dim_out)

    return self.out_proj(out_embeds)
```

```python
causal_mask = torch.triu(
    torch.ones(num_tokens, num_tokens, dtype=torch.bool, device=x.device),
    diagonal=1,
)
attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))
```

### The transformer block

<!--
Pre-norm. The norm sits inside the residual, and there are two adds per block,
which the architecture post's block diagram already shows.
-->

```python
def forward(self, x: Tensor) -> Tensor:
    x = x + self.drop_attn(self.attn(self.norm_attn(x)))
    x = x + self.drop_ff(self.ff(self.norm_ff(x)))
    return x
```

### Tied embeddings

<!--
One matrix read twice, from the input side and the output side. The guard is the
subtle half: `apply` visits the tied module too and would otherwise re-randomize
the embeddings a second time.
-->

```python
self.out_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)
# Weight tying: the output projection shares the embedding's weights.
self.out_head.weight = self.tok_emb.weight
```

```python
def _init_weights(self, module: nn.Module) -> None:
    # Tied to tok_emb.weight, so already initialized by the time this runs.
    if module is self.out_head:
        return
```

<!--
Named in a sentence each, no code: `GPTConfig`, the seven knobs. `LayerNorm`,
mean and variance over the last axis then a learned scale and shift, written out
rather than `nn.LayerNorm`. `GELU`, the tanh approximation of the error function.
`FeedForward`, a 4x expansion and a projection back.

Then the two smaller facts that close the section. The `__main__` block is a smoke
test that builds a 2x16 batch through a deliberately tiny config and prints three
shapes, so the file runs on its own. The residual-scale init,
1 / sqrt(2 * n_layers) applied to out_proj and fc_out, is the one initialization
decision in the file that is not the 0.02 normal everything else gets. The roadmap
records this file as a self-contained classical GPT-2 for reading -- bias on,
dropout 0.1, unconditional residual-scale init -- so that one is fair game as a
fifth quoted piece if the section reads light at four.
-->

The whole file is [model.py][model-source].

## The training loop

<!--
train.py is 301 lines, so it gets the same treatment. sample.py is a separate
83-line file the loop imports.

-->

### The constants

<!--
The run is defined here. --config defaults to baseline, and baseline is the run
this post reports; the other three configs are post 3's subject.
-->

```python
CONFIGS: dict[str, RunConfig] = {
    "baseline": RunConfig(vocab_size=1_000, emb_dim=8, n_heads=2, n_layers=4),
    "vocab": RunConfig(vocab_size=4_000, emb_dim=8, n_heads=2, n_layers=4),
    "params": RunConfig(vocab_size=1_000, emb_dim=128, n_heads=8, n_layers=6),
    "both": RunConfig(vocab_size=4_000, emb_dim=128, n_heads=8, n_layers=6),
}

MAX_STORIES = 200_000

STEPS = 10_000
BATCH_SIZE = 64
LR = 3e-3
SAMPLE_EVERY = 2_000
SEED = 123

CTX_LEN = 128
DROP_RATE = 0.1
PROMPT = "Once upon a time"
```

### The corpus, once

<!--
200,000 stories are tokenized once into two uint16 .bin files, and memmapped on
every later run. That is why a 10,000-step run takes minutes rather than hours.
`prepare`'s cache check is what makes the second run skip the work: meta.json
records the vocabulary the bins were built with, and any disagreement rebuilds
them. Quote a trimmed core of `prepare` rather than the whole function.
-->

### Batching

<!--
The next-token shift is the whole training objective: x is a window and y is the
same window moved one position, so the model is never told what it is predicting,
only asked to predict it.
-->

```python
def get_batch(split: str, batch_size: int, ctx_len: int) -> tuple[Tensor, Tensor]:
    tokens = load_tokens(split)
    # The -1 keeps the last window's target inside the array.
    starts = np.random.randint(0, len(tokens) - ctx_len - 1, size=batch_size)
    x = np.stack([tokens[start : start + ctx_len] for start in starts])
    y = np.stack([tokens[start + 1 : start + ctx_len + 1] for start in starts])
    return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))
```

### The learning rate

<!--
Linear warmup to LR over 100 steps, then cosine decay. The comment says why:
starting at the full rate spikes the loss early.
-->

```python
def get_lr(step: int, total: int, base_lr: float, min_lr: float) -> float:
    # Linear warmup, then cosine decay. Warmup is here because starting at the
    # full rate spikes the loss early on.
    if step < WARMUP_STEPS:
        return base_lr * (step + 1) / WARMUP_STEPS
    decay_ratio = (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS)
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (base_lr - min_lr)
```

### The step

<!--
Forward, cross_entropy on the flattened logits, backward, clip, step, and a log
every 25 steps into output/tensorboard/<config>/.
-->

```python
    x, y = get_batch("train", BATCH_SIZE, ctx_len)
    x, y = x.to(DEVICE), y.to(DEVICE)
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

    optimizer.zero_grad()
    loss.backward()
    # Returns the norm it measured, which is the pre-clip one -- the number
    # worth watching for spikes.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
```

### Sampling

<!--
sample.py, "the other half of a training run". sample_now is called every 2,000
steps from inside the loop, which is what produces §6. `generate` re-runs a full
forward pass per token -- the naive path post 4's KV cache replaces, worth one
forward-looking sentence.
-->

The whole file is [train.py][train-source], and the sampler is [sample.py][sample-source].

## The run

<!--
Lead with the single most legible number in the run. Loss starts at 6.9046,
essentially ln 1000 = 6.9078, the uniform-distribution value a freshly initialized
model sits at. That first number is a check that the wiring is right, not a
result.
-->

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

![Validation and training loss across 10,000 steps](/assets/img/femtochat/2026-12-27-implementation-of-femtochat/loss.png)

<!--
The curve is a steep drop to ~3.9 over the first ~1,000 steps and then a long
plateau.

val/loss sits BELOW train/loss for the whole plateau, which is how the two are
measured rather than a generalization result: train/loss is one freshly sampled
batch with dropout active, val/loss a fixed batch in eval() mode with dropout off.
Say so where the figure appears, because it is the first thing a reader will
misread.
-->

## The samples

<!--
Three samples from the fixed prompt `Once upon a time` at temperature 0.8 and
top-k 40, printed every 2,000 steps. Verbatim in REPORT.md; quoting in full or
trimming is your call.

  after step 0     0 of 104 tokens are <unk>. The untrained model emits the
                   marginal distribution -- real words, no order.
  after step 2000  18 of 104. `once upon a time there was a little ...`, a named
                   character, `one day,`, quoted dialogue, a closing beat.
  after step 8000  10 of 104. Sentence structure and story beats intact, the
                   content words mostly gone.

Across the five samples the <unk> count runs 0 -> 18 -> 13 -> 16 -> 10, and does
not fall as loss falls.
-->

## `<unk>` is the expected result, not a bug

<!--
Condensed from REPORT.md. The vocabulary is capped at 1,000 words while the corpus
uses more than 4,000, so 7.61% of train tokens and 7.67% of validation tokens
encode to <unk>. That makes it the second most frequent token in both splits,
behind `.` at 8.16% and ahead of `the` at 4.48%.

The model learns English syntax and story shape from a 128-token window, but the
word-level vocabulary spends its budget on the ~999 most common words. In the
roughly one context in thirteen where the true word was dropped, emitting <unk> is
the cheapest way to reduce cross-entropy, which is why the count wanders instead
of trending down.

State plainly that the samples were not tuned to look better than they are. That
is the honest reading of the design, and it sets up post 3.
-->

## It loses to a count table

<!--
The hinge of the arc. Post 1's 4-gram scored 2.3416 at the same vocabulary, so the
12,528-parameter toy at 3.8075 loses to a table of counts with no training in it.
It wins only against the 1,334,272-parameter config, and that comparison is post
3's.

Then the size arithmetic, which is the section's real content:
42,810,972 / 12,528 = 3,417 tokens per parameter, against Chinchilla's 20:1.

Read the plateau of §5 as what a starved model looks like rather than what a
converged one looks like. That is the reading that makes the next post's question
worth asking.

Close by naming the two candidates the arc hands forward. The architecture is
classical GPT-2 with learned absolute positions, so RoPE is the first structural
change to try, and the architecture post already promised modern variants later.
And the tokens-per-parameter ratio read the other way is the deliberate
over-training a chat model wants.
-->

$$\frac{42{,}810{,}972}{12{,}528} = 3{,}417$$

## Closing and next steps

<!--
Post 1's closing asked whether the toy is losing because it is badly built or badly
sized. This post cannot separate the two, so it hands both forward: is the model
wrong, or is it just small? Post 3 answers with Chinchilla and the vocabulary
scaling law.
-->

[tokenizer-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-23-tinystories/tokenizer.py
[model-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-27-implementation-of-femtochat/model.py
[train-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-27-implementation-of-femtochat/train.py
[sample-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-27-implementation-of-femtochat/sample.py
