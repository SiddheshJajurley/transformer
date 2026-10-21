"""Autoregressive generation: produce the target one token at a time.

During training (teacher forcing) the decoder always sees the *true* previous tokens. Here it
sees its *own* previous predictions, so an early mistake can push later tokens off course.
That gap is why a low training loss does not guarantee good generated text.
"""

from collections.abc import Sequence

import torch

from minirewrite.data.schema import (
    ALLOWED_STYLES,
    ALLOWED_TASKS,
    ALLOWED_TONES,
    normalize_label,
    normalize_text,
)
from minirewrite.model.transformer import Seq2SeqTransformer
from minirewrite.tokenizer.tokenizer import RewriteTokenizer


@torch.no_grad()
def greedy_generate(
    model: Seq2SeqTransformer,
    source_ids: torch.Tensor,
    source_mask: torch.Tensor,
    bos_id: int,
    eos_id: int,
    max_new_tokens: int,
) -> list[list[int]]:
    """Pick the most likely next token at every step. Returns one list of ids per row, without
    <bos>, ending with <eos> if the model produced one within `max_new_tokens`."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    was_training = model.training
    model.eval()  # turn dropout off
    try:
        memory = model.encode(source_ids, source_mask)  # computed once, reused at every step
        batch = source_ids.shape[0]
        generated = torch.full((batch, 1), bos_id, dtype=torch.long, device=source_ids.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=source_ids.device)
        for _ in range(max_new_tokens):
            decoder_mask = torch.ones_like(generated, dtype=torch.bool)
            logits = model.decode(generated, memory, source_mask, decoder_mask)  # (B, T, V)
            next_ids = logits[:, -1].argmax(dim=-1)  # (B,)
            # Rows that already ended keep emitting <eos>; they are cut off below.
            next_ids = torch.where(finished, torch.full_like(next_ids, eos_id), next_ids)
            generated = torch.cat([generated, next_ids[:, None]], dim=1)
            finished |= next_ids == eos_id
            if bool(finished.all()):
                break
        # No key/value cache: each step re-runs the decoder over the whole prefix. Simple and
        # fine for short texts; a cache is the standard optimization if generation is slow.
    finally:
        model.train(was_training)

    results = []
    for row in generated[:, 1:].tolist():
        results.append(row[: row.index(eos_id) + 1] if eos_id in row else row)
    return results


def rewrite(
    model: Seq2SeqTransformer,
    tokenizer: RewriteTokenizer,
    requests: Sequence[dict[str, str]],
    max_source_length: int,
    max_new_tokens: int,
) -> list[str]:
    """Rewrite each request ({"source", "task", "tone", "style"}) and return the texts.

    Inputs go through the same normalization as training data. Over-long sources are cut to
    `max_source_length` tokens, exactly as in training.
    """
    if not requests:
        return []
    device = next(model.parameters()).device
    encoded = []
    for request in requests:
        encoded.append(
            tokenizer.encode_source(
                normalize_text(request.get("source"), "source"),
                normalize_label(request.get("task"), ALLOWED_TASKS, "task"),
                normalize_label(request.get("tone"), ALLOWED_TONES, "tone"),
                normalize_label(request.get("style"), ALLOWED_STYLES, "style"),
                max_source_length,
            )
        )
    length = max(len(ids) for ids in encoded)
    source_ids = torch.full((len(encoded), length), tokenizer.pad_id, dtype=torch.long)
    for row, ids in enumerate(encoded):
        source_ids[row, : len(ids)] = torch.tensor(ids)
    source_ids = source_ids.to(device)
    outputs = greedy_generate(
        model,
        source_ids,
        source_ids != tokenizer.pad_id,
        tokenizer.bos_id,
        tokenizer.eos_id,
        max_new_tokens,
    )
    return [tokenizer.decode(ids) for ids in outputs]
