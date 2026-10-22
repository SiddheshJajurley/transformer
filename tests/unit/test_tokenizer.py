"""Tests for the shared tokenizer and the source/target sequence formats."""

from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from minirewrite.tokenizer.tokenizer import (
    CONTROL_TOKENS,
    RewriteTokenizer,
    control_token,
)


def test_special_token_ids_are_fixed(toy_tokenizer: RewriteTokenizer) -> None:
    assert (toy_tokenizer.pad_id, toy_tokenizer.bos_id, toy_tokenizer.eos_id) == (0, 1, 2)
    assert toy_tokenizer.vocab_size == 400


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("send me report asap", id="seen-text"),
        pytest.param("Zebras quixotically juggle 42 pyjamas!", id="unseen-words"),
        pytest.param("Thanks 🙏 for the 👨‍👩‍👧 photo", id="emoji"),
        pytest.param("कृपया रिपोर्ट भेजें", id="hindi-never-seen"),
        pytest.param("報告書を送ってください。", id="japanese-never-seen"),
        pytest.param("  two  spaces\tand\na newline ", id="whitespace"),
        pytest.param("Pneumonoultramicroscopicsilicovolcanoconiosis", id="long-word"),
        pytest.param("", id="empty"),
    ],
)
def test_any_text_round_trips(toy_tokenizer: RewriteTokenizer, text: str) -> None:
    # Byte-level BPE can always fall back to single bytes, so nothing becomes "unknown".
    assert toy_tokenizer.decode(toy_tokenizer.encode_text(text)) == text


def test_literal_special_token_text_stays_text(toy_tokenizer: RewriteTokenizer) -> None:
    ids = toy_tokenizer.encode_text("type <eos> or <pad> here")
    assert toy_tokenizer.eos_id not in ids and toy_tokenizer.pad_id not in ids
    assert toy_tokenizer.decode(ids) == "type <eos> or <pad> here"


def test_source_format(toy_tokenizer: RewriteTokenizer) -> None:
    ids = toy_tokenizer.encode_source(
        "send me report asap", "rewrite", "professional", "polite", 64
    )
    expected_controls = [
        toy_tokenizer._tokenizer.token_to_id(control_token("task", "rewrite")),
        toy_tokenizer._tokenizer.token_to_id(control_token("tone", "professional")),
        toy_tokenizer._tokenizer.token_to_id(control_token("style", "polite")),
    ]
    assert ids[:3] == expected_controls
    assert ids[-1] == toy_tokenizer.eos_id
    assert toy_tokenizer.decode(ids) == "send me report asap"  # controls are skipped


def test_target_format(toy_tokenizer: RewriteTokenizer) -> None:
    ids = toy_tokenizer.encode_target("Thank you.", 64)
    assert ids[0] == toy_tokenizer.bos_id and ids[-1] == toy_tokenizer.eos_id
    assert toy_tokenizer.encode_target("", 64) == [toy_tokenizer.bos_id, toy_tokenizer.eos_id]


def test_truncation_keeps_controls_and_end_tokens(toy_tokenizer: RewriteTokenizer) -> None:
    long_text = "send me report asap " * 20
    source = toy_tokenizer.encode_source(long_text, "rewrite", "neutral", "plain", 10)
    target = toy_tokenizer.encode_target(long_text, 10)
    assert len(source) == 10 and source[-1] == toy_tokenizer.eos_id
    assert len(target) == 10 and target[0] == toy_tokenizer.bos_id
    assert target[-1] == toy_tokenizer.eos_id


def test_too_small_max_length_is_rejected(toy_tokenizer: RewriteTokenizer) -> None:
    with pytest.raises(ValueError, match="at least 5"):
        toy_tokenizer.encode_source("hi", "rewrite", "neutral", "plain", 4)
    with pytest.raises(ValueError, match="at least 3"):
        toy_tokenizer.encode_target("hi", 2)


def test_unknown_control_label_is_rejected(toy_tokenizer: RewriteTokenizer) -> None:
    with pytest.raises(ValueError, match="<tone:sarcastic>"):
        toy_tokenizer.encode_source("hi", "rewrite", "sarcastic", "plain", 64)


def test_decode_stops_at_first_eos(toy_tokenizer: RewriteTokenizer) -> None:
    first = toy_tokenizer.encode_text("hello")
    ids = [toy_tokenizer.bos_id, *first, toy_tokenizer.eos_id, *toy_tokenizer.encode_text("junk")]
    assert toy_tokenizer.decode(ids) == "hello"


def test_save_and_load_give_identical_ids(toy_tokenizer: RewriteTokenizer, tmp_path: Path) -> None:
    toy_tokenizer.save(tmp_path)
    loaded = RewriteTokenizer.load(tmp_path)
    text = "Could you send it? 🙏"
    assert loaded.encode_text(text) == toy_tokenizer.encode_text(text)
    assert loaded.encode_text("<eos>") == toy_tokenizer.encode_text("<eos>")  # still escaped


def test_loading_a_missing_tokenizer_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train_tokenizer.py"):
        RewriteTokenizer.load(tmp_path)


def test_tokenizer_without_control_tokens_is_rejected() -> None:
    # Simulates a tokenizer trained before the label sets changed.
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["<pad>", "<bos>", "<eos>"])
    raw.train_from_iterator(["some text"], trainer)
    with pytest.raises(ValueError, match="retrain"):
        RewriteTokenizer(raw)


def test_every_label_has_a_control_token() -> None:
    assert "<task:rewrite>" in CONTROL_TOKENS and "<style:polite>" in CONTROL_TOKENS
    assert len(CONTROL_TOKENS) == len(set(CONTROL_TOKENS)) == 11


def test_vocab_too_small_is_rejected() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        RewriteTokenizer.train(["text"], vocab_size=100)
