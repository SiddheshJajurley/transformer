"""Feed-forward network, encoder layer, and decoder layer.

All layers are pre-norm: x + Sublayer(LayerNorm(x)). The original Transformer normalized after
the residual addition (post-norm). Pre-norm keeps gradients better behaved at the start of
training, so it needs less learning-rate tuning; the price is a final LayerNorm after the stack.
"""

import torch
from torch import nn

from minirewrite.model.attention import MultiHeadAttention


class FeedForward(nn.Module):
    """Applied to every position separately: Linear -> GELU -> Linear."""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, dim_feedforward, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, self_mask: torch.Tensor) -> torch.Tensor:
        """x (B, S, d_model); self_mask (B, 1, 1, S): every position may see every real token."""
        normed = self.self_attn_norm(x)
        x = x + self.dropout(self.self_attn(normed, normed, self_mask))
        return x + self.dropout(self.ff(self.ff_norm(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, dim_feedforward, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: torch.Tensor,
        cross_mask: torch.Tensor,
    ) -> torch.Tensor:
        """x (B, T, d_model); memory (B, S, d_model) from the encoder.

        self_mask (B, 1, T, T): causal, so position t sees only target positions <= t.
        cross_mask (B, 1, 1, S): every target position may see every real source token.
        """
        normed = self.self_attn_norm(x)
        x = x + self.dropout(self.self_attn(normed, normed, self_mask))
        x = x + self.dropout(self.cross_attn(self.cross_attn_norm(x), memory, cross_mask))
        return x + self.dropout(self.ff(self.ff_norm(x)))
