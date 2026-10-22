"""Tests for encoding examples and collating them into padded batches."""

import dataclasses

import pytest
import torch

from minirewrite.data.dataset import (
    IGNORE_INDEX,
    EncodedExample,
    RewriteDataset,
    collate,
    make_loader,
)
from minirewrite.data.schema import RewriteExample
from minirewrite.tokenizer.tokenizer import RewriteTokenizer

PAD, BOS, EOS = 0, 1, 2


def test_collate_shapes_shift_and_padding() -> None:
    items = [
        EncodedExample(source_ids=[5, 6, 7, EOS], target_ids=[BOS, 10, 11, 12, EOS]),
        EncodedExample(source_ids=[5, EOS], target_ids=[BOS, 20, EOS]),
    ]
    batch = collate(items, pad_id=PAD)

    assert batch.source_ids.tolist() == [[5, 6, 7, EOS], [5, EOS, PAD, PAD]]
    assert batch.source_mask.tolist() == [[True] * 4, [True, True, False, False]]
    # The decoder reads the target without its last token ...
    assert batch.decoder_input_ids.tolist() == [[BOS, 10, 11, 12], [BOS, 20, PAD, PAD]]
    # ... and at each position must predict the next token.
    assert batch.labels.tolist() == [[10, 11, 12, EOS], [20, EOS, IGNORE_INDEX, IGNORE_INDEX]]
    assert batch.decoder_mask.tolist() == [[True] * 4, [True, True, False, False]]
    assert batch.source_ids.dtype == batch.labels.dtype == torch.long


def test_batch_of_one_has_no_padding() -> None:
    batch = collate([EncodedExample([5, EOS], [BOS, 9, EOS])], pad_id=PAD)
    assert batch.source_mask.all() and batch.decoder_mask.all()
    assert (batch.labels != IGNORE_INDEX).all()


def test_empty_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        collate([], pad_id=PAD)


def test_target_never_leaks_into_the_source(
    toy_examples: list[RewriteExample], toy_tokenizer: RewriteTokenizer
) -> None:
    example = toy_examples[0]
    other = dataclasses.replace(example, target="A completely different target.")
    dataset = RewriteDataset([example, other], toy_tokenizer, 64, 64)
    assert dataset[0].source_ids == dataset[1].source_ids
    assert dataset[0].target_ids != dataset[1].target_ids


def test_truncation_is_counted(
    toy_examples: list[RewriteExample], toy_tokenizer: RewriteTokenizer
) -> None:
    dataset = RewriteDataset(toy_examples, toy_tokenizer, max_source_length=8, max_target_length=8)
    assert all(len(item.source_ids) <= 8 and len(item.target_ids) <= 8 for item in dataset.items)
    assert 0 < dataset.num_truncated_sources <= len(toy_examples)
    assert 0 < dataset.num_truncated_targets <= len(toy_examples)
    roomy = RewriteDataset(toy_examples, toy_tokenizer, 64, 64)
    assert roomy.num_truncated_sources == roomy.num_truncated_targets == 0


def test_loader_order_is_reproducible_and_keeps_the_last_small_batch(
    toy_examples: list[RewriteExample], toy_tokenizer: RewriteTokenizer
) -> None:
    dataset = RewriteDataset(toy_examples, toy_tokenizer, 64, 64)

    def order(seed: int) -> list[list[int]]:
        loader = make_loader(dataset, batch_size=4, pad_id=PAD, shuffle=True, seed=seed)
        return [batch.source_ids[:, 3].tolist() for batch in loader]

    assert order(seed=7) == order(seed=7)
    assert [len(rows) for rows in order(seed=7)] == [4, 2]  # 6 examples: 4 + final 2
