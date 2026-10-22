"""Tests for training pieces: schedule, loss, config, checkpoints, and failure handling."""

import math
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from minirewrite.data.dataset import EncodedExample, collate
from minirewrite.data.schema import RewriteExample
from minirewrite.model.transformer import ModelConfig, Seq2SeqTransformer
from minirewrite.training import trainer
from minirewrite.training.config import TrainConfig, load_config
from minirewrite.training.trainer import (
    MIN_LR_RATIO,
    _check_no_overlap,
    compute_loss,
    load_checkpoint,
    lr_multiplier,
    resolve_device,
)

PROJECT = Path(__file__).parents[2]


def test_lr_schedule_warms_up_then_decays() -> None:
    values = [lr_multiplier(step, warmup_steps=10, max_steps=100) for step in range(101)]
    assert values[0] == pytest.approx(0.1)
    assert values[9] == pytest.approx(1.0)  # end of warmup: peak
    assert all(a >= b for a, b in zip(values[10:], values[11:], strict=False))  # never rises
    assert values[100] == pytest.approx(MIN_LR_RATIO)


def test_loss_ignores_padding_and_weights_every_token_equally() -> None:
    torch.manual_seed(0)
    model = Seq2SeqTransformer(
        ModelConfig(
            vocab_size=30,
            d_model=16,
            num_heads=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=32,
            dropout=0.0,
        )
    )
    long = EncodedExample([5, 6, 2], [1, 10, 11, 12, 2])  # 4 target tokens
    short = EncodedExample([7, 2], [1, 20, 2])  # 2 target tokens, padded in the pair
    loss_long = compute_loss(model, collate([long], 0))
    loss_short = compute_loss(model, collate([short], 0))
    loss_pair = compute_loss(model, collate([long, short], 0))
    torch.testing.assert_close(loss_pair, (4 * loss_long + 2 * loss_short) / 6)


def test_project_configs_load() -> None:
    for name in ("debug.toml", "rtx4060.toml"):
        config = load_config(PROJECT / "configs" / name)
        assert config.model_config(vocab_size=400, pad_id=0).d_model > 0


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        pytest.param(
            "[data]\ntrain_path = 'a'\nval_path = 'b'\ntokenizer_dir = 'c'\n"
            "[training]\noutput_dir = 'd'\nlearning_rat = 1.0\n",
            r"unknown keys in \[training\]: \['learning_rat'\]",
            id="typo-in-a-valid-config",
        ),
        ("[data]\ntrain_path = 'a'\n", "required"),
        ("[modle]\n", "unknown keys in top level"),
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, toml: str, message: str) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(toml, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_invalid_training_values_are_rejected(
    make_train_config: Callable[..., TrainConfig],
) -> None:
    with pytest.raises(ValueError, match="device"):
        make_train_config(device="gpu")
    with pytest.raises(ValueError, match="precision"):
        make_train_config(precision="fp16")
    with pytest.raises(ValueError, match="max_positions"):
        make_train_config(model={"max_positions": 16}).model_config(400, 0)


@pytest.mark.skipif(torch.cuda.is_available(), reason="only meaningful without a GPU")
def test_requesting_cuda_without_a_gpu_fails_clearly() -> None:
    with pytest.raises(RuntimeError, match="check_env"):
        resolve_device("cuda")


def test_leakage_between_train_and_val_is_rejected(toy_examples: list[RewriteExample]) -> None:
    import dataclasses

    copy = dataclasses.replace(toy_examples[0], id="different_id", target="other target")
    with pytest.raises(ValueError, match="leakage"):
        _check_no_overlap(toy_examples, [copy])


def test_non_finite_loss_stops_training(
    make_train_config: Callable[..., TrainConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    def nan_loss(model, batch, label_smoothing=0.0):
        return model.embedding.weight.sum() * math.nan

    monkeypatch.setattr(trainer, "compute_loss", nan_loss)
    with pytest.raises(FloatingPointError, match="step 0"):
        trainer.train(make_train_config(max_steps=5))


def test_existing_run_is_not_overwritten(make_train_config: Callable[..., TrainConfig]) -> None:
    config = make_train_config(max_steps=2, eval_every=2)
    trainer.train(config)
    with pytest.raises(FileExistsError, match="--resume"):
        trainer.train(config)


def test_resume_without_checkpoint_fails(make_train_config: Callable[..., TrainConfig]) -> None:
    with pytest.raises(FileNotFoundError, match="last.pt"):
        trainer.train(make_train_config(), resume=True)


def test_checkpoint_from_a_different_model_is_rejected(
    make_train_config: Callable[..., TrainConfig],
) -> None:
    config = make_train_config(max_steps=2, eval_every=2)
    result = trainer.train(config)
    other = Seq2SeqTransformer(ModelConfig(vocab_size=400, d_model=32, num_heads=2))
    with pytest.raises(ValueError, match="was trained with"):
        load_checkpoint(result.output_dir / "last.pt", other)
