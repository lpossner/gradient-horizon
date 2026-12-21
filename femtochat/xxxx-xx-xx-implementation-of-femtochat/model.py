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
    def __init__(
        self,
        dim_in: int,  # I
        dim_out: int,  # C
        dropout: float,
        num_heads: int,  # H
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

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_tokens, _ = x.shape

        # Project input [B, T, I] -> [B, T, C] for all heads
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        # [B, T, C] -> [B, T, H, C/H], with H = num_heads and C/H = head_dim
        keys = keys.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
        queries = queries.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
        values = values.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
        # [B, T, H, C/H] -> [B, H, T, C/H]
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention scores: [B, H, T, T]
        attn_scores = (queries @ keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Causal mask as upper triangular matrix without main diagonal
        causal_mask = torch.triu(
            torch.ones(num_tokens, num_tokens, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        # Causal masking by setting masked logits to -inf
        attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))
        # Normalize scores to probabilities and apply attention dropout: [B, H, T, T]
        attn_weights = self.dropout(torch.softmax(attn_scores, dim=-1))

        # [B, H, T, T] @ [B, H, T, C/H] -> [B, H, T, C/H] -> [B, T, H, C/H]
        out_embeds = (attn_weights @ values).transpose(1, 2)
        # [B, T, H, C/H] -> [B, T, C]
        out_embeds = out_embeds.reshape(batch_size, num_tokens, self.dim_out)
        out_embeds = self.out_proj(out_embeds)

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
        return (
            0.5
            * x
            * (
                1.0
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
    attn: MultiHeadAttention
    ff: FeedForward
    norm_attn: LayerNorm
    norm_ff: LayerNorm
    drop_attn: nn.Dropout
    drop_ff: nn.Dropout

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(
            dim_in=config.emb_dim,
            dim_out=config.emb_dim,
            num_heads=config.n_heads,
            dropout=config.drop_rate,
            bias=config.bias,
        )
        self.ff = FeedForward(config)
        self.norm_attn = LayerNorm(config.emb_dim)
        self.norm_ff = LayerNorm(config.emb_dim)
        self.drop_attn = nn.Dropout(config.drop_rate)
        self.drop_ff = nn.Dropout(config.drop_rate)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_attn(self.attn(self.norm_attn(x)))
        x = x + self.drop_ff(self.ff(self.norm_ff(x)))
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
        self.out_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)
        # Weight tying: the output projection shares weights with the input embedding
        self.out_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        self._apply_residual_scale_init(blocks)

    def _init_weights(self, module: nn.Module) -> None:
        # Out_head.weight is tok_emb.weight (tied), so it is already initialized
        if module is self.out_head:
            return
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _apply_residual_scale_init(self, blocks: list[TransformerBlock]) -> None:
        residual_scale = 1.0 / math.sqrt(2 * len(blocks))
        for block in blocks:
            for module in (block.attn.out_proj, block.ff.fc_out):
                nn.init.normal_(
                    module.weight, mean=0.0, std=self.config.init_std * residual_scale
                )

    def forward(self, in_idx: Tensor) -> Tensor:
        _, T = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(T, device=in_idx.device))
        x = tok_embeds + pos_embeds  # [B, T, C]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)

        return logits


if __name__ == "__main__":
    config = GPTConfig(
        vocab_size=512,
        ctx_len=16,
        emb_dim=8,
        n_heads=2,
        n_layers=4,
        drop_rate=0.1,
    )
    model = GPT(config)

    batch_size = 2
    in_idx = torch.randint(
        low=0, high=config.vocab_size, size=(batch_size, config.ctx_len)
    )

    logits = model(in_idx)
    print(f"Input indices shape: {in_idx.shape}")
    print(f"Logits shape: {logits.shape}")

    probs = F.softmax(logits, dim=-1)  # [B, T, vocab_size]
    print(f"Probabilities shape: {probs.shape}")
