"""Tests for scaled dot-product attention and multi-head attention."""

import math

import pytest
import torch

from minirewrite.model.attention import MultiHeadAttention, scaled_dot_product_attention


def test_hand_computed_tiny_example() -> None:
    # One query, two keys. Scores = q.k / sqrt(2) = [1/sqrt(2), 0].
    q = torch.tensor([[1.0, 0.0]])
    k = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    v = torch.tensor([[10.0], [20.0]])
    out, weights = scaled_dot_product_attention(q, k, v)

    s = 1 / math.sqrt(2)
    w0 = math.exp(s) / (math.exp(s) + 1.0)
    torch.testing.assert_close(weights, torch.tensor([[w0, 1 - w0]]))
    torch.testing.assert_close(out, torch.tensor([[10 * w0 + 20 * (1 - w0)]]))


def test_shapes_and_rows_sum_to_one() -> None:
    q, k, v = torch.randn(2, 3, 5, 8), torch.randn(2, 3, 7, 8), torch.randn(2, 3, 7, 4)
    out, weights = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 3, 5, 4) and weights.shape == (2, 3, 5, 7)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 3, 5))


def test_masked_keys_get_zero_weight_and_cannot_change_the_output() -> None:
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 1, 3, 4), torch.randn(1, 1, 5, 4), torch.randn(1, 1, 5, 4)
    mask = torch.tensor([True, True, True, False, False])  # last two keys are padding
    out, weights = scaled_dot_product_attention(q, k, v, mask)
    assert (weights[..., 3:] == 0).all()

    v_changed, k_changed = v.clone(), k.clone()
    v_changed[..., 3:, :] = 1000.0
    k_changed[..., 3:, :] = -1000.0
    out_changed, _ = scaled_dot_product_attention(q, k_changed, v_changed, mask)
    torch.testing.assert_close(out, out_changed)


def test_non_bool_mask_is_rejected() -> None:
    x = torch.randn(1, 2, 4)
    with pytest.raises(TypeError, match="bool"):
        scaled_dot_product_attention(x, x, x, torch.ones(2, 2))


def test_mismatched_query_and_key_sizes_are_rejected() -> None:
    with pytest.raises(ValueError, match="sizes differ"):
        scaled_dot_product_attention(
            torch.randn(1, 2, 4), torch.randn(1, 2, 3), torch.randn(1, 2, 3)
        )


def test_multi_head_shapes_and_divisibility() -> None:
    attention = MultiHeadAttention(d_model=16, num_heads=4, dropout=0.0)
    query, memory = torch.randn(2, 5, 16), torch.randn(2, 9, 16)
    mask = torch.ones(2, 1, 1, 9, dtype=torch.bool)
    assert attention(query, memory, mask).shape == (2, 5, 16)
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_model=10, num_heads=4, dropout=0.0)
