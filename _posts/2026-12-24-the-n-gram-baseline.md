---
title: "The n-gram baseline"
date: 2026-12-24
categories: []
tags: []
description: "The n-gram language model as a simple approach for language modeling. It serves as a baseline for Femtochat."
mermaid: true
math: true
---

## Introduction
This post is about the n-gram language model as a simple approach for language modeling. I will use it as a baseline for **Femtochat**'s first implementation.

## The architecture of the n-gram language model
The n-gram language model estimates the probability of a token $p(t_i \mid t_{i-n+1}, \ldots, t_{i-1})$ given a finite history of $n-1$ preceding tokens $(t_{i-n+1}, \ldots, t_{i-1})$. Shannon introduced this idea in [his 1948 paper][shannon-paper].

The token probabilities $p(t_i \mid t_{i-n+1}, \ldots, t_{i-1})$ in an n-gram language model are estimated from a training corpus. The counts are stored in a lookup table, and each probability is computed by dividing the count of an n-gram by the count of its first $n-1$ tokens. The table is shown below.

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'transparent','primaryColor':'#e7ecfd','primaryTextColor':'#111827','primaryBorderColor':'#4f5fd0','lineColor':'#6b7280','titleColor':'#6b7280','edgeLabelBackground':'#ffffff','clusterBkg':'transparent','clusterBorder':'#9aa5b1'},'flowchart':{'subGraphTitleMargin':{'top':4,'bottom':26},'nodeSpacing':16,'rankSpacing':26,'padding':6}}}%%
flowchart TB
    classDef io    fill:#eef1f5,stroke:#9aa5b1,color:#111827
    classDef entries fill:#ffffff,stroke:#4a5568,color:#111827
    classDef dist  fill:#f4e8fb,stroke:#8b5cd6,stroke-width:1.5px,color:#111827

    hist["history<br/>(the, cat)"]:::io

    subgraph LUT["Lookup table"]
        tbl["<span style='font-family:monospace;white-space:nowrap'><span style='background:rgb(228,246,234)'>(the, cat, sat)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;42</span><br/><span style='background:rgb(228,246,234)'>(the, cat, slept)&nbsp;&nbsp;&nbsp;31</span><br/><span style='background:rgb(228,246,234)'>(the, cat, ran)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;12</span><br/>...&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;15<br/>(the, dog, barked)&nbsp;&nbsp;51</span>"]:::entries
    end

    p["next-token distribution<br/><span style='white-space:nowrap'>sat 0.42 &middot; slept 0.31 &middot; ran 0.12 &middot; &hellip;</span>"]:::dist

    hist -.->|look up| LUT
    LUT -->|divide| p
```

## Smoothing techniques for dealing with unseen data
The probabilities are estimated from the counts in the lookup table:

$$p(t_i \mid t_{i-n+1}, \ldots, t_{i-1}) = \frac{p(t_{i-n+1}, \ldots, t_{i-1}, t_i)}{p(t_{i-n+1}, \ldots, t_{i-1})} = \frac{c(t_{i-n+1}, \ldots, t_{i-1}, t_i)}{c(t_{i-n+1}, \ldots, t_{i-1})}$$

Filling the table means counting every n-gram in the training corpus. Unseen tokens or histories leave zeros in the numerator or denominator. Smoothing techniques avoid this. Chen and Goodman compare the common ones in [their 1996 paper][chen-goodman-paper]. One of them adds a constant $k$ to each count:

$$p_1(t_i) = \frac{c(t_i) + k}{N + kV}$$

where $N$ is the number of tokens in the corpus and $V$ the vocabulary size. Another blends the probabilities of different orders of n-gram models together:

$$p_n(t_i \mid t_{i-n+1}, \ldots, t_{i-1}) = \lambda \frac{c(t_{i-n+1}, \ldots, t_i)}{c(t_{i-n+1}, \ldots, t_{i-1})} + (1 - \lambda) p_{n-1}(t_i \mid t_{i-n+2}, \ldots, t_{i-1})$$

where an unseen history's maximum-likelihood term is taken as zero.

## How I implement and score the model
An implementation of an n-gram model can be found [here][ngram-source]. I tried to make the implementation educational and easy to read. The main functionality lives in the class `NGramTable`, whose two most important methods are `fit` and `logprob`.

The `fit` method is shown below. I create $n$ column vectors that are shifted by $0 \ldots n-1$ positions, count the occurrences, and store them in a lookup table for all orders $1 \ldots n$.

```python
def fit(self, tokens) -> Self:
    # zip(*slices) walks the stream once per order, one tuple per position:
    # the whole of what this file's speed buys.
    tokens = _as_token_list(tokens)
    self.counts = {
        n: Counter(zip(*(tokens[i:] for i in range(n))))
        for n in range(1, self.order + 1)
    }
    return self
```

The `logprob` method is shown below. My implementation smooths the unigram by adding a constant and interpolates every order above it, since Chen and Goodman found that this approach works best. It returns one log-probability per predicted token. The cross-entropy can be computed by negating and averaging them:

$$\text{cross-entropy} = -\frac{1}{T} \sum_{i=1}^{T} \log p(t_i \mid t_{i-n+1}, \ldots, t_{i-1})$$

$T$ counts only the positions with a full history, which is where the loop below starts. It is the same quantity the Transformer in **Femtochat** minimizes as its training loss. The cross-entropy is the average negative log-probability the model assigns to the token that actually came next. Perplexity is the exponential of the cross-entropy:

$$\text{perplexity} = \exp(\text{cross-entropy})$$

It is the size of the uniform distribution the model is equivalent to. This means the model is as uncertain as if it were choosing uniformly from a number of $\text{perplexity}$ elements.

```python
def logprob(self, tokens) -> list[float]:
    """log p(w_t | history), one value per position past the first window."""
    tokens = _as_token_list(tokens)
    if len(tokens) < self.order:
        raise ValueError(f"need at least {self.order} tokens, got {len(tokens)}")

    # The bottom of the chain, and the only level needing smoothing. V is
    # the vocabulary's size, not the number of distinct tokens the stream
    # happened to contain.
    total = self.counts[1].total()
    denominator_total = total + self.k * self.vocab_size

    out = []
    for i in range(self.order - 1, len(tokens)):
        target = (tokens[i],)
        p = (self.counts[1][target] + self.k) / denominator_total
        for n in range(2, self.order + 1):
            history = tuple(tokens[i - n + 1 : i])
            seen = self.counts[n - 1][history]
            # An unseen history has no maximum-likelihood estimate, so the
            # numerator is zero -- but the lower order still loses weight.
            p_ml = self.counts[n][history + target] / seen if seen else 0.0
            p = self.lam * p_ml + (1.0 - self.lam) * p
        out.append(math.log(p))
    return out
```

## The numbers
I fit the model on the full TinyStories train split and scored on a fraction of the validation tokens for vocabulary sizes of 1,000 and 4,000. The hyperparameter `lam` is tuned per order on a 10% holdout slice of the train split. The vocabulary sizes, orders, tuned `lam`, and the corresponding cross-entropy and perplexity are shown in the table below.

| vocabulary | order | lam | cross-entropy | perplexity |
|---|---|---|---|---|
| 1,000 | 1 | 1.000 | 5.0869 | 161.9 |
| 1,000 | 2 | 0.999 | 3.2204 | 25.0 |
| 1,000 | 3 | 0.950 | 2.5822 | 13.2 |
| 1,000 | 4 | 0.700 | 2.3416 | 10.4 |
| 4,000 | 1 | 1.000 | 5.5626 | 260.5 |
| 4,000 | 2 | 0.990 | 3.5213 | 33.8 |
| 4,000 | 3 | 0.850 | 2.8457 | 17.2 |
| 4,000 | 4 | 0.700 | 2.6381 | 14.0 |

## Closing and next steps
At order 4 the n-gram model scores 2.3416 cross-entropy and 10.4 perplexity at a vocabulary of 1,000, and 2.6381 and 14.0 at 4,000. I will compare these numbers with the first iteration of the **Femtochat** Transformer in a later post.

[shannon-paper]: https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf
[chen-goodman-paper]: https://arxiv.org/pdf/cmp-lg/9606011
[ngram-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-24-the-n-gram-baseline/ngram.py
