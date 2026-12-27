---
title: "Implementation of Femtochat"
date: 2026-12-27
categories: []
tags: []
description: "The transformer block of the Femtochat decoder in PyTorch, with its multi-head attention, layer norm and feed-forward layer."
math: true
---

## Introduction

I implement the autoregressive causal decoder I describe and show in the architecture post's [decoder section][arch-decoder]. It consists of an embedding layer with token and positional embeddings, multiple transformer blocks, a final layer norm, and a linear layer called the LM head. Each block contains a multi-head attention layer, a feed-forward layer that uses a `GELU` activation function, and a layer norm. The LM head turns the final embeddings into logits over the vocabulary, which a Softmax turns into a probability distribution of next tokens.

The model is written in PyTorch. Every layer is an `nn.Module` whose `forward` takes a `Tensor` and returns a `Tensor`. A tensor of shape `[B, T, C]` travels through the architecture, with the batch size `B`, the number of tokens `T` and the embedding dimension `C`. PyTorch supplies the token and positional embeddings, the linear layers and the dropout layers, while the multi-head attention, layer norm, and the `GELU` activation function are written out by hand. The full implementation is in [`model.py`][model-source].

Since most of the modules are supplied by PyTorch, I will focus on the transformer block and the `GELU` activation function inside its feed-forward layer.

## Transformer block

A Transformer block consists of a multi-head attention layer and a feed-forward layer, both with a dropout layer, a layer norm and a residual connection, shown in the architecture post's [Transformer block diagram][arch-block].

The dropout layer randomly sets the values of an input tensor to zero during training to mitigate overfitting. The layer norm normalizes each token embedding to zero mean and unit variance and then rescales it with learned parameters to stabilize training. The residual connection mitigates vanishing gradients by letting tensors flow parallel to the other processing steps.

The multi-head attention layer ensures that the model learns features depending on the token embeddings of the context, and the feed-forward layer ensures that it learns features for each token embedding separately.

```python
def forward(self, x: Tensor) -> Tensor:
    x = x + self.drop_attn(self.attn(self.norm_attn(x)))
    x = x + self.drop_ff(self.ff(self.norm_ff(x)))
    return x
```

### Multi-head attention

The multi-head attention computes how much each token attends to the others and updates them using that context. The input embeddings are projected separately to `key`, `query` and `value` and then reshaped from `[B, T, C]` into `[B, T, H, C/H]`, splitting the embedding dimension into multiple heads of dimension `C/H`. The attention scores are then computed in each attention head, scaled with the inverse square root of the head dimension and causally masked such that they only attend to preceding tokens and themselves. The mask is applied to the scores before the Softmax, setting the masked entries to $-\infty$. The resulting scores are transformed using a Softmax function into attention weights, which are then used to compute a weighted sum of the `value`. The resulting embeddings in each head are then reassembled and linearly projected to the final embedding of the multi-head attention.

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

### Feed-forward layer

The feed-forward layer is a small two-layer network applied to each token position separately. It starts with a linear projection into a space four times as wide, is followed by a nonlinear activation function and is finished by another linear projection back to the embedding dimension. The activation function I chose is `GELU`, which is nonzero for negative inputs and smooth everywhere. For large positive inputs it converges to the identity function. The version I wrote is an approximation and is more efficient than the exact version. It is shown below.

![GELU activation function](/assets/img/femtochat/2026-12-27-implementation-of-femtochat/gelu.png)

```python
def forward(self, x: Tensor) -> Tensor:
    return self.fc_out(self.gelu(self.fc_in(x)))
```

## Closing and next steps

Like most modern language models, **Femtochat** uses the Transformer architecture. The core idea lies in the attention mechanism, whose implementation I described in this post along with the feed-forward layer. I will do a training run using this implementation in a later post.

[arch-block]: {% post_url 2026-11-15-architecture-of-femtochat %}#starting-point-for-language-models-transformer-architecture
[arch-decoder]: {% post_url 2026-11-15-architecture-of-femtochat %}#default-model-for-language-generation-autoregressive-causal-decoder
[model-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-27-implementation-of-femtochat/model.py
