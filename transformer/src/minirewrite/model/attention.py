"""Scaled dot-product attention and multi-head attention.

Mask convention used everywhere in this package: a boolean tensor where True means
"this query position may attend to this key position".
"""

import math

import torch
from torch import nn


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """softmax(Q K^T / sqrt(d)) V.

    query (..., Tq, d), key (..., Tk, d), value (..., Tk, dv); mask broadcastable to (..., Tq, Tk).
    Returns the output (..., Tq, dv) and the attention weights (..., Tq, Tk).
    """
    if query.shape[-1] != key.shape[-1]:
        raise ValueError(f"query and key sizes differ: {query.shape[-1]} vs {key.shape[-1]}")
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])  # (..., Tq, Tk)
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError(f"mask must be bool (True = may attend), got {mask.dtype}")
        # The most negative finite value rather than -inf: exp() of it is 0, and a row with no
        # allowed key gives uniform weights instead of NaN. The model checks inputs so that
        # every row has at least one allowed key.
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ value, weights


class MultiHeadAttention(nn.Module):
    """Project to `num_heads` smaller attention problems, run them in parallel, recombine."""

    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % num_heads:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, query: torch.Tensor, key_value: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """query (B, Tq, d_model), key_value (B, Tk, d_model); mask broadcasts to (B, 1, Tq, Tk)."""
        q = self._split_heads(self.q_proj(query))  # (B, H, Tq, head_dim)
        k = self._split_heads(self.k_proj(key_value))  # (B, H, Tk, head_dim)
        v = self._split_heads(self.v_proj(key_value))
        out, _ = scaled_dot_product_attention(q, k, v, mask, self.dropout)  # (B, H, Tq, head_dim)
        batch, _, length, _ = out.shape
        # Back to (B, Tq, H * head_dim). contiguous() because transpose only changes strides.
        out = out.transpose(1, 2).contiguous().view(batch, length, self.num_heads * self.head_dim)
        return self.out_proj(out)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
