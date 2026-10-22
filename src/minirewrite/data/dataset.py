"""Turn validated examples into padded tensor batches for the model.

Shapes (B = batch size, S = longest source in the batch, T = longest target in the batch - 1):
    source_ids         (B, S)  long   control tokens + source tokens + <eos>, then <pad>
    source_mask        (B, S)  bool   True where source_ids is a real token
    decoder_input_ids  (B, T)  long   <bos> y1 ... yn, then <pad>   (target minus its last token)
    decoder_mask       (B, T)  bool   True where decoder_input_ids is a real token
    labels             (B, T)  long   y1 ... yn <eos>, then -100    (target minus its first token)

Position t of decoder_input_ids is trained to predict labels[t], the next target token.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import torch
from torch.utils.data import DataLoader, Dataset

from minirewrite.data.schema import RewriteExample
from minirewrite.tokenizer.tokenizer import RewriteTokenizer

# PyTorch's cross_entropy skips targets equal to this value, so padding adds nothing to the loss.
IGNORE_INDEX = -100


@dataclass(frozen=True)
class EncodedExample:
    source_ids: list[int]
    target_ids: list[int]  # <bos> ... <eos>


@dataclass(frozen=True)
class Batch:
    source_ids: torch.Tensor
    source_mask: torch.Tensor
    decoder_input_ids: torch.Tensor
    decoder_mask: torch.Tensor
    labels: torch.Tensor

    def to(self, device: torch.device | str) -> "Batch":
        return Batch(*(tensor.to(device) for tensor in vars(self).values()))


class RewriteDataset(Dataset[EncodedExample]):
    """Tokenizes every example once, up front. Fine for datasets that fit in RAM."""

    def __init__(
        self,
        examples: Sequence[RewriteExample],
        tokenizer: RewriteTokenizer,
        max_source_length: int,
        max_target_length: int,
    ) -> None:
        self.items: list[EncodedExample] = []
        self.num_truncated_sources = 0
        self.num_truncated_targets = 0
        for example in examples:
            # The source is built from the source text and controls only, never from the target.
            source_ids = tokenizer.encode_source(
                example.source, example.task, example.tone, example.style, max_source_length
            )
            target_ids = tokenizer.encode_target(example.target, max_target_length)
            # 4 = three control tokens + <eos>; 2 = <bos> + <eos>.
            self.num_truncated_sources += (
                len(tokenizer.encode_text(example.source)) + 4 > max_source_length
            )
            self.num_truncated_targets += (
                len(tokenizer.encode_text(example.target)) + 2 > max_target_length
            )
            self.items.append(EncodedExample(source_ids, target_ids))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> EncodedExample:
        return self.items[index]


def collate(items: Sequence[EncodedExample], pad_id: int) -> Batch:
    """Pad a list of encoded examples into one Batch (see the module docstring for shapes)."""
    if not items:
        raise ValueError("cannot collate an empty batch")
    batch_size = len(items)
    source_len = max(len(item.source_ids) for item in items)
    target_len = max(len(item.target_ids) for item in items) - 1

    source_ids = torch.full((batch_size, source_len), pad_id, dtype=torch.long)
    decoder_input_ids = torch.full((batch_size, target_len), pad_id, dtype=torch.long)
    labels = torch.full((batch_size, target_len), IGNORE_INDEX, dtype=torch.long)
    for row, item in enumerate(items):
        source = torch.tensor(item.source_ids, dtype=torch.long)
        target = torch.tensor(item.target_ids, dtype=torch.long)
        source_ids[row, : len(source)] = source
        decoder_input_ids[row, : len(target) - 1] = target[:-1]  # drop the final <eos>
        labels[row, : len(target) - 1] = target[1:]  # drop the leading <bos>

    return Batch(
        source_ids=source_ids,
        source_mask=source_ids != pad_id,
        decoder_input_ids=decoder_input_ids,
        decoder_mask=labels != IGNORE_INDEX,
        labels=labels,
    )


def make_loader(
    dataset: RewriteDataset, batch_size: int, pad_id: int, shuffle: bool, seed: int = 0
) -> DataLoader[Batch]:
    """A DataLoader whose shuffle order depends only on `seed`, so runs can be repeated."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=partial(collate, pad_id=pad_id),
        generator=generator,
    )
