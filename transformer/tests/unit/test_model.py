"""Tests for the full model: shapes, masking, padding invariance, and gradients."""

import pytest
import torch

from minirewrite.model.transformer import ModelConfig, Seq2SeqTransformer, sinusoidal_positions

VOCAB, PAD = 50, 0


@pytest.fixture
def model() -> Seq2SeqTransformer:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=VOCAB,
        d_model=32,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=64,
        dropout=0.1,
        max_positions=32,
    )
    return Seq2SeqTransformer(config).eval()  # eval: dropout off, so outputs are comparable


def ids(*rows: list[int]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long)


def run(model: Seq2SeqTransformer, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return model(source, source != PAD, target, target != PAD)


def test_output_shape_with_different_source_and_target_lengths(model: Seq2SeqTransformer) -> None:
    source = torch.randint(3, VOCAB, (2, 7))
    target = torch.randint(3, VOCAB, (2, 3))
    assert run(model, source, target).shape == (2, 3, VOCAB)


def test_future_target_tokens_cannot_change_earlier_predictions(model: Seq2SeqTransformer) -> None:
    source = ids([5, 6, 7, 2])
    target = ids([1, 10, 11, 12, 13])
    changed = target.clone()
    changed[0, 3] = 40  # change position 3 only

    before, after = run(model, source, target), run(model, source, changed)
    torch.testing.assert_close(before[:, :3], after[:, :3])  # positions 0-2 cannot see position 3
    assert not torch.allclose(before[:, 3:], after[:, 3:])  # positions 3-4 can


def test_source_padding_does_not_change_the_output(model: Seq2SeqTransformer) -> None:
    target = ids([1, 10, 11])
    plain = run(model, ids([5, 6, 7, 2]), target)
    padded = run(model, ids([5, 6, 7, 2, PAD, PAD, PAD]), target)
    torch.testing.assert_close(plain, padded)


def test_target_padding_does_not_change_real_positions(model: Seq2SeqTransformer) -> None:
    source = ids([5, 6, 7, 2])
    plain = run(model, source, ids([1, 10, 11]))
    padded = run(model, source, ids([1, 10, 11, PAD, PAD]))
    torch.testing.assert_close(plain, padded[:, :3])


def test_each_row_in_a_batch_is_independent(model: Seq2SeqTransformer) -> None:
    alone = run(model, ids([5, 6, 2]), ids([1, 10]))
    batched = run(model, ids([5, 6, 2, PAD], [8, 9, 9, 2]), ids([1, 10, PAD], [1, 30, 31]))
    torch.testing.assert_close(alone[0], batched[0, :2])


def test_backward_gives_finite_gradients_to_every_parameter(model: Seq2SeqTransformer) -> None:
    model.train()
    logits = run(model, torch.randint(3, VOCAB, (2, 6)), torch.randint(3, VOCAB, (2, 4)))
    logits.sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_too_long_input_is_rejected(model: Seq2SeqTransformer) -> None:
    with pytest.raises(ValueError, match="max_positions"):
        run(model, torch.randint(3, VOCAB, (1, 33)), ids([1, 10]))


def test_empty_sequence_is_rejected(model: Seq2SeqTransformer) -> None:
    with pytest.raises(ValueError, match="real token"):
        run(model, ids([PAD, PAD]), ids([1, 10]))


def test_mismatched_ids_and_mask_are_rejected(model: Seq2SeqTransformer) -> None:
    source = ids([5, 6, 2])
    with pytest.raises(ValueError, match="batch, length"):
        model.encode(source, torch.ones(1, 4, dtype=torch.bool))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"d_model": 30, "num_heads": 4}, "divisible"),
        ({"d_model": 9, "num_heads": 3}, "even"),
        ({"num_encoder_layers": 0}, "positive"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ModelConfig(vocab_size=VOCAB, **overrides)


def test_positions_are_unique_and_bounded() -> None:
    table = sinusoidal_positions(max_positions=64, d_model=16)
    assert table.shape == (64, 16)
    assert table.abs().max() <= 1.0
    assert len({tuple(row.tolist()) for row in table}) == 64  # every position is distinguishable


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (training laptop)")
def test_cuda_matches_cpu(model: Seq2SeqTransformer) -> None:
    source, target = ids([5, 6, 7, 2]), ids([1, 10, 11])
    on_cpu = run(model, source, target)
    on_gpu = run(model.to("cuda"), source.to("cuda"), target.to("cuda")).cpu()
    torch.testing.assert_close(on_gpu, on_cpu, rtol=1e-4, atol=1e-4)
