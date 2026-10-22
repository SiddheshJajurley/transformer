"""End-to-end tests: train on the six toy examples, then check memorization and resuming.

A model that cannot memorize six examples has a bug (masking, target shift, optimizer, or
decoding). Passing this test does NOT mean the model is good; it means the pipeline is wired
correctly. Generalization is measured on real validation data.
"""

import json
from collections.abc import Callable

import pytest
import torch

from minirewrite.data.schema import RewriteExample
from minirewrite.inference.generate import rewrite
from minirewrite.training import trainer
from minirewrite.training.config import TrainConfig


def test_tiny_model_memorizes_the_toy_examples(
    make_train_config: Callable[..., TrainConfig], toy_examples: list[RewriteExample]
) -> None:
    result = trainer.train(make_train_config(max_steps=300))

    logged = [
        json.loads(line) for line in (result.output_dir / "metrics.jsonl").read_text().splitlines()
    ]
    train_losses = [record["loss"] for record in logged if record["split"] == "train"]
    assert train_losses[0] > 10 * train_losses[-1]  # the loss really went down
    assert result.last_train_loss < 0.05

    # Loss alone is not proof: check the generated text itself.
    model, tokenizer = trainer.load_model_for_inference(result.output_dir, checkpoint="last.pt")
    requests = [
        {"source": ex.source, "task": ex.task, "tone": ex.tone, "style": ex.style}
        for ex in toy_examples
    ]
    outputs = rewrite(model, tokenizer, requests, max_source_length=64, max_new_tokens=64)
    assert outputs == [ex.target for ex in toy_examples]


def test_interrupted_and_resumed_training_matches_an_uninterrupted_run(
    make_train_config: Callable[..., TrainConfig],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # batch_size 4 with 6 examples = 2 steps per epoch. A checkpoint at step 45 lands in the
    # middle of an epoch, so resuming must also replay the data order correctly. Dropout is on,
    # so the random state must be restored as well.
    settings = {"max_steps": 60, "batch_size": 4, "eval_every": 15, "log_every": 15}
    model_settings = {"dropout": 0.1}

    uninterrupted = trainer.train(
        make_train_config(
            output_dir=tmp_path_factory.mktemp("full"), model=model_settings, **settings
        )
    )

    interrupted_config = make_train_config(
        output_dir=tmp_path_factory.mktemp("interrupted"), model=model_settings, **settings
    )
    real_compute_loss = trainer.compute_loss
    calls = {"train": 0}

    def crash_after_step_45(model, batch, label_smoothing=0.0):
        if model.training:
            calls["train"] += 1
            if calls["train"] == 46:
                raise KeyboardInterrupt("simulated Ctrl+C at step 46")
        return real_compute_loss(model, batch, label_smoothing)

    monkeypatch.setattr(trainer, "compute_loss", crash_after_step_45)
    with pytest.raises(KeyboardInterrupt):
        trainer.train(interrupted_config)
    monkeypatch.setattr(trainer, "compute_loss", real_compute_loss)

    resumed = trainer.train(interrupted_config, resume=True)
    assert resumed.step == uninterrupted.step == 60

    full_state = torch.load(uninterrupted.output_dir / "last.pt", weights_only=True)
    resumed_state = torch.load(resumed.output_dir / "last.pt", weights_only=True)
    for name, tensor in full_state["model"].items():
        assert torch.equal(tensor, resumed_state["model"][name]), name
