---
title: "Scaling and training the first iteration of Femtochat"
date: 2027-01-03
categories: []
tags: []
description: ""
math: true
---

## Introduction
This post is about the scaling as well as the training of the first iteration of **Femtochat**. I want to build an intuition for the number of parameters and the number of tokens used for training, as well as how the amount of compute and wall-clock time needed for training scale. This post shows how I chose the number of parameters and the number of training tokens, how the training is implemented, how I estimated the amount of compute and wall-clock time needed, and finally how a training run compares with the results I obtained with the [n-gram baseline model][ngram-post]. I also show text that the trained model generates.

## Scaling the model
To get an idea of how to balance the number of parameters against the amount of tokens used for training, I read the paper [Training Compute-Optimal Large Language Models][compute-optimal-models-paper]. The authors derive the optimal ratio of $N$ parameters to $D$ training tokens given a compute budget $C \approx 6ND$ in FLOPs by training a series of small models and find the combination of $N$ and $D$ that yields the smallest cross-entropy loss. The authors then train larger models to validate their findings. A well-known result of the paper is that the ratio of training tokens to parameters $D/N$ should be around 20. I used this heuristic to adjust the number of tokens $D$ that I used for training to the number of parameters $N$. To find that $N$, I trained twenty small models with ten different compute budgets $C$ and measured the wall-clock time needed on my machine. Each compute budget $C$ is configured in two ways, one on a narrow model with more training tokens and another one on a wide model with fewer training tokens.

This lets me extrapolate the training time for a bigger model. I set a wall-clock time limit of 3 hours and used it to extrapolate the number of parameters $N$ that fits the budget. The final model has 6,607,360 parameters and is trained on 620,000 stories, which equals 132,145,152 training tokens. The results are shown below.

![Step time against parameters for the twenty timed allocations](/assets/img/femtochat/2027-01-03-scaling-and-training-the-first-iteration-of-femtochat/time-vs-n.png)

## The training script
The training script defines some constants. The batch size is the number of sequences that are used in one step, and the context length is the number of tokens in each one. The learning rate scales the update that is applied to each parameter, the drop rate is the probability that a unit is dropped, and the prompt is used to generate sample texts. The seed makes the weight initialization and the batch draws reproducible, the log interval sets how often the loss is recorded, and the device determines the backend used to train the model.

```python
BATCH_SIZE = 64
LR = 3e-3
CTX_LEN = 128
DROP_RATE = 0.1
WARMUP_STEPS = 100
SEED = 123
LOG_EVERY = 25
SAMPLE_EVERY = 2_000
PROMPT = "Once upon a time"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
```

A step draws a batch of `BATCH_SIZE` windows of `CTX_LEN` tokens at random offsets. For each position the target is the actual next token. The forward pass returns a distribution over the vocabulary for all `CTX_LEN` tokens. The loss is the cross-entropy loss between the distributions and the targets. The backward pass computes the gradients with respect to that loss for every parameter. The norm of the gradients is clipped and used by an optimizer which uses the current and past gradients to compute an update step. The update step is scaled by the learning rate `LR` and gets applied to every parameter. The learning rate is adapted over the training run and gets ramped up linearly in early training steps while decaying like a cosine in later training steps. The training loop and its code are shown below.

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'transparent','primaryColor':'#e7ecfd','primaryTextColor':'#111827','primaryBorderColor':'#4f5fd0','lineColor':'#6b7280','titleColor':'#6b7280','edgeLabelBackground':'#ffffff','clusterBkg':'transparent','clusterBorder':'#9aa5b1'},'flowchart':{'subGraphTitleMargin':{'top':4,'bottom':26},'nodeSpacing':16,'rankSpacing':26,'padding':6,'wrappingWidth':250}}}%%
flowchart TB
    classDef data  fill:#fdf1dc,stroke:#c98a2e,stroke-width:1.5px,color:#111827
    classDef pass  fill:#e6ecfd,stroke:#4f5fd0,stroke-width:1.5px,color:#111827
    classDef loss  fill:#fbe4ec,stroke:#c94a7a,stroke-width:1.5px,color:#111827
    classDef clip  fill:#ddf0ee,stroke:#2f9c92,stroke-width:1.5px,color:#111827
    classDef upd   fill:#e2f3e6,stroke:#3f9a5d,stroke-width:1.5px,color:#111827
    classDef sched fill:#f1e7fb,stroke:#8b5cd6,stroke-width:1.5px,color:#111827

    subgraph LOOP["one step &times; 16,131"]
        direction TB
        b["batch<br/>64 windows of 128 tokens"]:::data
        f["forward pass<br/>a distribution for every position"]:::pass
        l["cross-entropy loss<br/>against the true next token"]:::loss
        g["backward pass<br/>a gradient for every parameter"]:::pass
        c["clip the gradient norm to 1.0"]:::clip
        u["AdamW step"]:::upd
        b --> f --> l --> g --> c --> u
        u -->|next step| b
    end

    lr["learning rate<br/>warmup, then cosine decay"]:::sched
    lr -.-> u
```

```python
for step in range(preset.steps):
    lr = get_lr(step, preset.steps, LR, min_lr)
    for group in optimizer.param_groups:
        group["lr"] = lr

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

The loss starts at about 6.9 nats and decreases quickly at first. It then converges to about 1.7 nats and is not decreasing further. This is typical behaviour that can be observed when training large language models. At first the weights are initialized randomly and every next token for every sequence is equally likely. Therefore the loss starts at around $-\text{ln}(\frac{1}{V})$, which in our case is $-\text{ln}(\frac{1}{1000}) \approx 6.9$. After a number of training steps the model saturates and hits a limit determined by the number of parameters $N$. The training and validation losses are shown below. It can be seen that the training loss is noisier because it is logged more often and that the validation loss stays close to the training loss, which means that the model is not overfitting.

![Training and validation loss for the final run](/assets/img/femtochat/2026-12-28-training-of-femtochat/loss.png)

## Generated text

I generated a few tokens based on the sample prompt `Once upon a time`. The generated text is consistent in itself but contains many `<unk>` tokens. This is expected because we use a vocabulary size of 1,000, which is not enough to cover all the tokens in the training data. Therefore the training data contains a large number of `<unk>` tokens, which the model then predicts when generating text. The generated text is shown below.

```
once upon a time there was a little girl who was so happy. she had <unk> of <unk> and <unk> to show them off to her friends. one day, she was walking through the park looking for something special. as she was walking around, she spotted something shiny and <unk>. it was a <unk>! she looked very important and decided to keep it safe. she took it home and showed it to her mom. her mom said," wow! your <unk> is very special to me. can you <unk> it to the
```

## Comparison with the n-gram baseline model

The n-gram baseline model of order 4 scores 2.5017 cross-entropy over the full validation split at a vocabulary of 1,000, and the model trained in this post scores 1.7120 on the same split. The Transformer is 0.79 nats ahead. Both numbers are measured on all 4,534,219 validation tokens, which makes them directly comparable.

| | V=1000 |
|---|---|
| n-gram, order 4, full split | 2.5017 |
| best transformer | **1.7120** |

## Closing and next steps

The first iteration of **Femtochat** is a 6,607,360-parameter Transformer trained on 132,145,152 tokens of TinyStories in 3.69 hours on an M1 Mac, and it beats the n-gram count table by 0.79 nats. The vocabulary is the next thing left to fix. With 1,000 words 7.61% of the training tokens encode to `<unk>` and the model spends part of its capacity predicting that token instead of a word. Replacing the word-level tokenizer with a learned subword one and scaling the model up are the next steps.

[compute-optimal-models-paper]: https://arxiv.org/abs/2203.15556
[ngram-post]: {% post_url 2026-12-24-the-n-gram-baseline %}
