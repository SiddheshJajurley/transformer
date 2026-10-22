"""Tests for greedy generation, using a scripted fake model so outcomes are exact."""

import pytest
import torch
from torch import nn

from minirewrite.data.schema import ValidationError
from minirewrite.inference.generate import greedy_generate, rewrite
from minirewrite.model.transformer import ModelConfig, Seq2SeqTransformer
from minirewrite.tokenizer.tokenizer import RewriteTokenizer

BOS, EOS, VOCAB = 1, 2, 10


class ScriptedModel(nn.Module):
    """Emits a fixed token sequence per row, regardless of input."""

    def __init__(self, scripts: list[list[int]]) -> None:
        super().__init__()
        self.scripts = scripts
        self.dummy = nn.Parameter(torch.zeros(1))

    def encode(self, source_ids: torch.Tensor, source_mask: torch.Tensor) -> torch.Tensor:
        return torch.zeros(source_ids.shape[0], 1, 1)

    def decode(self, decoder_input_ids, memory, source_mask, decoder_mask) -> torch.Tensor:
        step = decoder_input_ids.shape[1] - 1  # tokens generated so far
        logits = torch.zeros(decoder_input_ids.shape[0], decoder_input_ids.shape[1], VOCAB)
        for row, script in enumerate(self.scripts):
            logits[row, -1, script[min(step, len(script) - 1)]] = 1.0
        return logits


def generate(scripts: list[list[int]], max_new_tokens: int = 5) -> list[list[int]]:
    source = torch.ones(len(scripts), 3, dtype=torch.long)
    return greedy_generate(ScriptedModel(scripts), source, source.bool(), BOS, EOS, max_new_tokens)


def test_immediate_end_of_sequence() -> None:
    assert generate([[EOS]]) == [[EOS]]


def test_no_end_token_stops_at_the_limit() -> None:
    assert generate([[7]], max_new_tokens=4) == [[7, 7, 7, 7]]


def test_rows_finishing_at_different_times_are_cut_separately() -> None:
    assert generate([[5, EOS], [5, 6, 7, EOS], [8]], max_new_tokens=5) == [
        [5, EOS],
        [5, 6, 7, EOS],
        [8, 8, 8, 8, 8],
    ]


def test_training_mode_is_restored() -> None:
    model = ScriptedModel([[EOS]]).train()
    source = torch.ones(1, 3, dtype=torch.long)
    greedy_generate(model, source, source.bool(), BOS, EOS, 3)
    assert model.training


def test_zero_new_tokens_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        generate([[EOS]], max_new_tokens=0)


@pytest.fixture
def tiny_model(toy_tokenizer: RewriteTokenizer) -> Seq2SeqTransformer:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=toy_tokenizer.vocab_size,
        d_model=32,
        num_heads=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        max_positions=64,
    )
    return Seq2SeqTransformer(config)


def test_rewrite_handles_unusual_unicode(
    tiny_model: Seq2SeqTransformer, toy_tokenizer: RewriteTokenizer
) -> None:
    requests = [
        {"source": "  नमस्ते 🙏 ", "task": "Rewrite", "tone": "friendly", "style": "plain"},
        {"source": "short", "task": "shorten", "tone": "neutral", "style": "concise"},
    ]
    outputs = rewrite(tiny_model, toy_tokenizer, requests, max_source_length=64, max_new_tokens=8)
    assert len(outputs) == 2 and all(isinstance(text, str) for text in outputs)


def test_rewrite_validates_input(
    tiny_model: Seq2SeqTransformer, toy_tokenizer: RewriteTokenizer
) -> None:
    assert rewrite(tiny_model, toy_tokenizer, [], 64, 8) == []
    bad_inputs = [
        {"source": "   ", "task": "rewrite", "tone": "neutral", "style": "plain"},
        {"source": "hi", "task": "rewrite", "tone": "sarcastic", "style": "plain"},
        {"source": "hi", "task": "rewrite", "style": "plain"},  # tone missing
    ]
    for request in bad_inputs:
        with pytest.raises(ValidationError):
            rewrite(tiny_model, toy_tokenizer, [request], 64, 8)
