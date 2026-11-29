import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class GPTConfig:
    vocab_size: int
    ctx_len: int
    emb_dim: int
    n_heads: int
    n_layers: int
    drop_rate: float = 0.1
    bias: bool = True
    init_std: float = 0.02


class MultiHeadAttention(nn.Module):
    causal_mask: Tensor

    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        ctx_len: int,
        dropout: float,
        num_heads: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        assert dim_out % num_heads == 0

        self.dim_out = dim_out
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads

        self.W_query = nn.Linear(dim_in, dim_out, bias=bias)
        self.W_key = nn.Linear(dim_in, dim_out, bias=bias)
        self.W_value = nn.Linear(dim_in, dim_out, bias=bias)
        self.out_proj = nn.Linear(dim_out, dim_out, bias=bias)
        self.dropout = nn.Dropout(dropout)

        # Needed by the explicit return_weights path below, since
        # scaled_dot_product_attention cannot expose attention weights.
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(ctx_len, ctx_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def forward(
        self, x: Tensor, return_weights: bool = False
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        batch_size, num_tokens, _ = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
        values = values.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
        queries = queries.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_weights: Tensor | None = None
        # sdpa can't expose weights, so return_weights forces the explicit path
        # regardless of the default.
        if return_weights:
            attn_scores = (queries @ keys.transpose(-2, -1)) * (
                1.0 / math.sqrt(self.head_dim)
            )
            mask = self.causal_mask[:num_tokens, :num_tokens]
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            out_embeds = (attn_weights @ values).transpose(1, 2)
        else:
            dropout_p = self.dropout.p if self.training else 0.0
            out_embeds = F.scaled_dot_product_attention(
                queries, keys, values, is_causal=True, dropout_p=dropout_p
            ).transpose(1, 2)

        # Combine heads, where self.dim_out = self.num_heads * self.head_dim
        out_embeds = out_embeds.reshape(batch_size, num_tokens, self.dim_out)
        out_embeds = self.out_proj(out_embeds)  # optional projection

        if return_weights:
            return out_embeds, attn_weights
        return out_embeds


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        # Constant kept as a Python float so nothing is re-materialized on the
        # host each call (and no CPU/CUDA tensor mismatch under torch.compile).
        return (
            0.5
            * x
            * (
                1
                + torch.tanh(
                    math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))
                )
            )
        )


class FeedForward(nn.Module):
    fc_in: nn.Linear
    gelu: GELU
    fc_out: nn.Linear

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(config.emb_dim, 4 * config.emb_dim, bias=config.bias)
        self.gelu = GELU()
        self.fc_out = nn.Linear(4 * config.emb_dim, config.emb_dim, bias=config.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc_out(self.gelu(self.fc_in(x)))


class TransformerBlock(nn.Module):
    att: MultiHeadAttention
    ff: FeedForward
    norm1: LayerNorm
    norm2: LayerNorm
    drop_attn: nn.Dropout
    drop_ff: nn.Dropout

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.att = MultiHeadAttention(
            dim_in=config.emb_dim,
            dim_out=config.emb_dim,
            ctx_len=config.ctx_len,
            num_heads=config.n_heads,
            dropout=config.drop_rate,
            bias=config.bias,
        )
        self.ff = FeedForward(config)
        self.norm1 = LayerNorm(config.emb_dim)
        self.norm2 = LayerNorm(config.emb_dim)
        self.drop_attn = nn.Dropout(config.drop_rate)
        self.drop_ff = nn.Dropout(config.drop_rate)

    def forward(self, x: Tensor) -> Tensor:
        # Pre-norm residual block (GPT-2 style).
        x = x + self.drop_attn(self.att(self.norm1(x)))
        x = x + self.drop_ff(self.ff(self.norm2(x)))
        return x


class GPT(nn.Module):
    tok_emb: nn.Embedding
    pos_emb: nn.Embedding
    drop_emb: nn.Module
    trf_blocks: nn.Sequential
    final_norm: LayerNorm
    out_head: nn.Linear

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.emb_dim)
        self.pos_emb = nn.Embedding(config.ctx_len, config.emb_dim)
        self.drop_emb = nn.Dropout(config.drop_rate)

        blocks = [TransformerBlock(config) for _ in range(config.n_layers)]
        self.trf_blocks = nn.Sequential(*blocks)

        self.final_norm = LayerNorm(config.emb_dim)
        # GPT-2's output projection is the tied embedding matrix with no bias
        # (matmul(h, wte, transpose_b=True)), so unlike every other Linear here
        # it does not take config.bias.
        self.out_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)
        # Weight tying (GPT-2 style): input and output embeddings share one matrix,
        # which is why nn.Linear's [vocab_size, emb_dim] weight lines up with
        # nn.Embedding's. Roughly halves the embedding parameter count.
        self.out_head.weight = self.tok_emb.weight

        # nn.Embedding's default init has std=1.0; left alone, the tied output
        # projection above would blow up logit magnitude (loss >> ln(vocab_size)
        # at init). GPT-2-style N(0, init_std) keeps init sane for both roles.
        self.apply(self._init_weights)
        # GPT-2 folds this into its own _init_weights: shrink each residual
        # branch's output projection by 1/sqrt(2*n_layers) so variance doesn't
        # compound with depth.
        self._apply_residual_scale_init(blocks)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _apply_residual_scale_init(self, blocks: list[TransformerBlock]) -> None:
        scale = 1.0 / math.sqrt(2 * len(blocks))
        for block in blocks:
            for module in (block.att.out_proj, block.ff.fc_out):
                nn.init.normal_(
                    module.weight, mean=0.0, std=self.config.init_std * scale
                )

    def forward(self, in_idx: Tensor) -> Tensor:
        _batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)

        return logits
