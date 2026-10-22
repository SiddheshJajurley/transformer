"""Training configuration, loaded from a TOML file with [data], [model] and [training] tables.

Unknown keys are errors, so a typo such as `learning_rat` fails loudly instead of silently
falling back to a default. Relative paths are resolved from the current directory, which is
the project root when you use the commands in the README.
"""

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from minirewrite.model.transformer import ModelConfig


@dataclass(frozen=True)
class DataConfig:
    train_path: Path
    val_path: Path
    tokenizer_dir: Path
    max_source_length: int = 128
    max_target_length: int = 128


@dataclass(frozen=True)
class OptimConfig:
    output_dir: Path
    batch_size: int = 32
    max_steps: int = 10_000
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    label_smoothing: float = 0.1
    seed: int = 0
    device: str = "auto"  # "auto", "cpu", or "cuda"
    precision: str = "fp32"  # "fp32", or "bf16" (CUDA only)
    log_every: int = 50
    eval_every: int = 500
    num_eval_samples: int = 64  # validation examples decoded with greedy search at each eval
    early_stopping_patience: int = 0  # evaluations without improvement before stopping; 0 = off

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"device must be auto, cpu or cuda, got {self.device!r}")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError(f"precision must be fp32 or bf16, got {self.precision!r}")
        for name in ("batch_size", "max_steps", "log_every", "eval_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"training.{name} must be positive")
        if self.warmup_steps < 0 or self.early_stopping_patience < 0:
            raise ValueError("warmup_steps and early_stopping_patience must not be negative")


@dataclass(frozen=True)
class TrainConfig:
    data: DataConfig
    training: OptimConfig
    # Model settings except vocab_size, which comes from the trained tokenizer.
    model: dict[str, Any] = field(default_factory=dict)

    def model_config(self, vocab_size: int, pad_id: int) -> ModelConfig:
        config = ModelConfig(vocab_size=vocab_size, pad_id=pad_id, **self.model)
        needed = max(self.data.max_source_length, self.data.max_target_length)
        if config.max_positions < needed:
            raise ValueError(
                f"model.max_positions ({config.max_positions}) < longest sequence ({needed})"
            )
        return config


def load_config(path: str | Path) -> TrainConfig:
    if tomllib is None:
        raise RuntimeError("tomllib is not available in Python < 3.11. Please install tomli: pip install tomli")
    with Path(path).open("rb") as file:
        raw = tomllib.load(file)
    _reject_unknown(raw, {"data", "model", "training"}, "top level")
    data = _build(
        DataConfig, raw.get("data", {}), "data", paths={"train_path", "val_path", "tokenizer_dir"}
    )
    training = _build(OptimConfig, raw.get("training", {}), "training", paths={"output_dir"})
    model = raw.get("model", {})
    model_keys = {f.name for f in fields(ModelConfig)} - {"vocab_size", "pad_id"}
    _reject_unknown(model, model_keys, "[model]")
    return TrainConfig(data=data, training=training, model=model)


def _build(cls: type, values: dict[str, Any], table: str, paths: set[str]) -> Any:
    _reject_unknown(values, {f.name for f in fields(cls)}, f"[{table}]")
    converted = {key: Path(value) if key in paths else value for key, value in values.items()}
    try:
        return cls(**converted)
    except TypeError as error:  # a required key is missing
        raise ValueError(f"[{table}]: {error}") from error


def _reject_unknown(values: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"unknown keys in {where}: {unknown}; allowed: {sorted(allowed)}")
