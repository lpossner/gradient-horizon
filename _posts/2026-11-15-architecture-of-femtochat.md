---
title: "Architecture of Femtochat"
date: 2026-11-15
categories: []
tags: []
description: "An autoregressive decoder in the style of GPT-2 and NanoGPT, built as a simpler version of Nanochat."
mermaid: true
math: true
---

## Introduction
This post is about the high-level architecture of **Femtochat**. In later posts I will show concrete implementations and training runs of the model.

## Starting point for language models: Transformer architecture
Language models see text as a sequence of tokens $(t_1, \ldots, t_n)$. They map each token $t_i$ to an embedding vector $e_i$, turning the token sequence into an embedding sequence $(e_1, \ldots, e_n)$.

As with most modern LLMs, **Femtochat** is based on the Transformer architecture introduced by [Vaswani et al.][attention-is-all-you-need-arxiv]. A Transformer stacks multiple Transformer blocks. Each block takes a sequence of input embeddings $e_1, \ldots, e_n$ and outputs a transformed sequence of embeddings of the same length.

Inside a block, the embeddings pass through an attention layer that computes how much each token attends to the others and updates the representations using that context. Comparing tokens within one sequence gives self-attention, while comparing tokens across two sequences gives cross-attention.

The updated embeddings then pass through a feed-forward layer that processes each token position separately. Residual connections and layer normalization help keep training stable, with layer norm placed before each sub-block in the diagram below. Each sub-block also contains a dropout layer, which randomly sets part of the activations to zero during training to mitigate overfitting. The original Transformer placed layer norm after each sub-block instead; later models, GPT-2 among them, moved it in front, and **Femtochat** follows them.

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'transparent','primaryColor':'#e7ecfd','primaryTextColor':'#111827','primaryBorderColor':'#4f5fd0','lineColor':'#6b7280','titleColor':'#6b7280','clusterBkg':'transparent','clusterBorder':'#9aa5b1'},'flowchart':{'subGraphTitleMargin':{'top':4,'bottom':26},'nodeSpacing':16,'rankSpacing':26,'padding':6}}}%%
flowchart TB
    classDef io      fill:#eef1f5,stroke:#9aa5b1,color:#111827
    classDef compute fill:#e7ecfd,stroke:#4f5fd0,stroke-width:1.5px,color:#111827
    classDef norm    fill:#e4f6ea,stroke:#3f9e5e,color:#111827
    classDef dropout fill:#fdeae8,stroke:#bf5b52,color:#111827
    classDef plus    fill:#ffffff,stroke:#4a5568,stroke-width:1.5px,color:#111827

    subgraph BLK["Transformer block"]
        direction TB
        xin("x"):::io
        ln1("Layer norm"):::norm
        att("Multi-head<br/>self-attention"):::compute
        dr1("Dropout"):::dropout
        a1(("<span style='font-size:1.6em;line-height:1'>+</span>")):::plus
        ln2("Layer norm"):::norm
        ff("Feed-forward<br/>layer"):::compute
        dr2("Dropout"):::dropout
        a2(("<span style='font-size:1.6em;line-height:1'>+</span>")):::plus
        yout("y"):::io
        xin --> ln1 --> att --> dr1 --> a1 --> ln2 --> ff --> dr2 --> a2
        xin -.-> a1
        a1 -.-> a2
        a2 --> yout
    end
```

The original Transformer architecture was introduced for machine translation and is a sequence-to-sequence model.

It consists of two stacks of Transformer blocks called the encoder and the decoder. The encoder uses the form of self-attention described above. The decoder only compares each embedding with preceding embeddings and itself, that is, $e_i$ with $e_1, \ldots, e_i$. This is achieved by masking all the other embeddings and is called causal self-attention.

In both, positional encodings are added to the token embeddings to encode each token's position in the sequence. During training, the decoder receives target tokens shifted right by one step, so that it predicts the next token at each position.

The encoder and the decoder are connected by a cross-attention layer in each decoder block. The decoder sequence attends to the encoder's output sequence, so the decoder can use information from the input sequence while generating each output token. The original Transformer architecture is shown below.

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'transparent','primaryColor':'#e7ecfd','primaryTextColor':'#111827','primaryBorderColor':'#4f5fd0','lineColor':'#6b7280','titleColor':'#6b7280','edgeLabelBackground':'#ffffff','clusterBkg':'transparent','clusterBorder':'#9aa5b1'},'flowchart':{'subGraphTitleMargin':{'top':4,'bottom':26},'nodeSpacing':16,'rankSpacing':26,'padding':6}}}%%
flowchart TB
    classDef io      fill:#eef1f5,stroke:#9aa5b1,color:#111827
    classDef embed   fill:#fff3d6,stroke:#d9a13b,color:#111827
    classDef block   fill:#e7ecfd,stroke:#4f5fd0,stroke-width:1.5px,color:#111827
    classDef head    fill:#f4e8fb,stroke:#8b5cd6,stroke-width:1.5px,color:#111827

    %% Both stacks are the block drawn above, repeated, so each stays
    %% collapsed to one box: encoder with plain self-attention, decoder
    %% with causal self-attention and a cross-attention stage.
    subgraph ENC["encoder &middot; N layers"]
        direction TB
        ei["Input tokens<br/>source sequence"]:::io
        ee["Input embedding<br/>+ positional encoding"]:::embed
        eb("Transformer block × N<br/>self-attention"):::block
        eo["encoder output"]:::io
        ei --> ee --> eb --> eo
    end

    subgraph DEC["decoder &middot; N layers"]
        direction TB
        di["Output tokens<br/>shifted right"]:::io
        de["Output embedding<br/>+ positional encoding"]:::embed
        db("Transformer block × N<br/>causal self-attention<br/>+ cross-attention"):::block
        dh["Linear + Softmax"]:::head
        di --> de --> db --> dh
    end

    %% Keys and values leave the encoder stack as the decoder stack's
    %% cross-attention input. No invisible link between the stacks: dagre
    %% then sets them side by side, the encoder to the right, which is the
    %% only way this arrow can land on a node.
    eo ==> db
```

## Default model for language generation: autoregressive causal decoder
Most modern language models generate one token at a time. For this, they use only the causal decoder side of the original Transformer. Given preceding tokens $(t_1, \ldots, t_i)$, each embedding attends only to earlier tokens and to itself in order to predict the next token $t_{i+1}$. This is called autoregressive generation. To predict the next token, a linear layer called the LM head projects the transformed embedding of $t_i$ into a vector of length $V$, the number of tokens in the tokenizer. A Softmax layer then turns those scores into a probability distribution $p(t_{i+1} \mid t_1, \ldots, t_i)$.

The architecture is shown below.

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'transparent','primaryColor':'#e7ecfd','primaryTextColor':'#111827','primaryBorderColor':'#4f5fd0','lineColor':'#6b7280','titleColor':'#6b7280','clusterBkg':'transparent','clusterBorder':'#9aa5b1'},'flowchart':{'subGraphTitleMargin':{'top':4,'bottom':26},'nodeSpacing':16,'rankSpacing':26,'padding':6}}}%%
flowchart TB
    classDef io      fill:#eef1f5,stroke:#9aa5b1,color:#111827
    classDef embed   fill:#fff3d6,stroke:#d9a13b,color:#111827
    classDef block   fill:#e7ecfd,stroke:#4f5fd0,stroke-width:1.5px,color:#111827
    classDef norm    fill:#e4f6ea,stroke:#3f9e5e,color:#111827
    classDef head    fill:#f4e8fb,stroke:#8b5cd6,stroke-width:1.5px,color:#111827

    %% The same block as the first figure, stacked: no cross-attention,
    %% and self-attention masked so a token only sees the ones before it.
    subgraph MOD["Autoregressive causal decoder"]
        direction TB
        ti["Input tokens<br/>prompt sequence"]:::io
        te["Token embedding<br/>+ positional encoding"]:::embed
        tb("Transformer block × N<br/>causal self-attention"):::block
        fn["Final layer norm"]:::norm
        lm["Linear layer<br/>LM head"]:::head
        sm["Softmax<br/>next-token probabilities"]:::head

        ti --> te --> tb --> fn --> lm --> sm
    end
```

## Closing and next steps
Modern language models use many [variants][llm-architecture-gallery] of this architecture. In this first iteration, **Femtochat** uses the classical GPT-2-style architecture that [NanoGPT][nanogpt-github] also uses, not the more modern components of [Nanochat][nanochat-github]. I will try modern improvements like RoPE, RMSNorm, and SwiGLU later, once the baseline is up and running.

[nanogpt-github]: https://github.com/karpathy/nanoGPT
[nanochat-github]: https://github.com/karpathy/nanochat/
[attention-is-all-you-need-arxiv]: https://arxiv.org/abs/1706.03762
[llm-architecture-gallery]: https://sebastianraschka.com/llm-architecture-gallery/
