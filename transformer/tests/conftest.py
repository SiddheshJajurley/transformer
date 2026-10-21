"""Shared fixtures. The tokenizer here is trained on the six toy examples: fine for testing
behavior, meaningless as a real vocabulary."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from minirewrite.data.jsonl import read_jsonl
from minirewrite.data.schema import RewriteExample
from minirewrite.tokenizer.tokenizer import RewriteTokenizer
from minirewrite.training.config import DataConfig, OptimConfig, TrainConfig

FIXTURES = Path(__file__).parent / "fixtures"
TOY_TRAIN = FIXTURES / "toy_rewrites.jsonl"
TOY_VAL = FIXTURES / "toy_rewrites_val.jsonl"

TINY_MODEL = {
    "d_model": 64,
    "num_heads": 2,
    "num_encoder_layers": 2,
    "num_decoder_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.0,
    "max_positions": 64,
}


@pytest.fixture(scope="session")
def toy_examples() -> list[RewriteExample]:
    return read_jsonl(TOY_TRAIN)


@pytest.fixture(scope="session")
def toy_tokenizer(toy_examples: list[RewriteExample]) -> RewriteTokenizer:
    texts = [text for ex in toy_examples for text in (ex.source, ex.target)]
    return RewriteTokenizer.train(texts, vocab_size=400)


@pytest.fixture(scope="session")
def toy_tokenizer_dir(
    tmp_path_factory: pytest.TempPathFactory, toy_tokenizer: RewriteTokenizer
) -> Path:
    directory = tmp_path_factory.mktemp("toy_tokenizer")
    toy_tokenizer.save(directory)
    return directory


@pytest.fixture
def make_train_config(tmp_path: Path, toy_tokenizer_dir: Path) -> Callable[..., TrainConfig]:
    """Build a tiny CPU training config; keyword arguments override [training] values."""

    def factory(model: dict[str, Any] | None = None, **training: Any) -> TrainConfig:
        settings: dict[str, Any] = {
            "output_dir": tmp_path / "run",
            "batch_size": 6,
            "max_steps": 300,
            "learning_rate": 3e-3,
            "warmup_steps": 20,
            "label_smoothing": 0.0,
            "device": "cpu",
            "log_every": 50,
            "eval_every": 100,
            "num_eval_samples": 2,
        }
        settings.update(training)
        return TrainConfig(
            data=DataConfig(TOY_TRAIN, TOY_VAL, toy_tokenizer_dir, 64, 64),
            training=OptimConfig(**settings),
            model={**TINY_MODEL, **(model or {})},
        )

    return factory
