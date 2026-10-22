"""Tests for the data contract in minirewrite.data.schema.

Every record here is a toy example written by hand to exercise one validation rule. They are
test data only: too few and too artificial to train on.
"""

import dataclasses

import pytest

from minirewrite.data.schema import (
    FIELD_NAMES,
    ErrorCode,
    RewriteExample,
    ValidationError,
    parse_record,
    parse_records,
)


def make_raw(**overrides: object) -> dict[str, object]:
    """A valid raw record. Each test overrides only the fields it is about."""
    raw: dict[str, object] = {
        "id": "example_001",
        "source": "send me report asap",
        "task": "rewrite",
        "tone": "professional",
        "style": "polite",
        "target": "Could you please send me the report as soon as possible?",
    }
    raw.update(overrides)
    return raw


def problem_codes(error: ValidationError) -> set[tuple[str | None, ErrorCode]]:
    return {(problem.field, problem.code) for problem in error.problems}


# --- Accepted records ---------------------------------------------------------------------


def test_valid_record_is_parsed_unchanged() -> None:
    assert parse_record(make_raw()) == RewriteExample(
        id="example_001",
        source="send me report asap",
        task="rewrite",
        tone="professional",
        style="polite",
        target="Could you please send me the report as soon as possible?",
    )


def test_example_is_immutable() -> None:
    example = parse_record(make_raw())
    with pytest.raises(dataclasses.FrozenInstanceError):
        example.source = "changed"  # type: ignore[misc]


def test_identical_source_and_target_is_allowed() -> None:
    # Legitimate for text that needs no change; a later data-quality report can count these.
    example = parse_record(make_raw(source="Thank you.", target="Thank you."))
    assert example.source == example.target


@pytest.mark.parametrize(
    "record_id",
    [
        pytest.param("a" * 128, id="max-length"),
        pytest.param("7", id="single-digit"),
        pytest.param("split-a.v2_001", id="dot-dash-underscore"),
    ],
)
def test_valid_ids_are_accepted(record_id: str) -> None:
    assert parse_record(make_raw(id=record_id)).id == record_id


@pytest.mark.parametrize(
    ("field", "raw_value", "expected"),
    [
        pytest.param("source", "  send me report asap \n", "send me report asap", id="whitespace"),
        pytest.param("source", "\u00a0send it\u00a0", "send it", id="no-break-spaces"),
        pytest.param("target", "Line one\r\nLine two", "Line one\nLine two", id="crlf"),
        pytest.param("target", "Line one\rLine two", "Line one\nLine two", id="lone-cr"),
        pytest.param("source", "cafe\u0301", "caf\u00e9", id="nfc-composes-accent"),
        pytest.param("source", "\ufeffsend\u200b it\u2060", "send it", id="invisible-characters"),
        # Removal must happen before stripping: strip() stops at a zero-width space, because
        # it is not whitespace, and would leave the inner spaces behind.
        pytest.param("source", "\u200b send it \u200b", "send it", id="invisible-then-whitespace"),
        pytest.param("tone", "Professional", "professional", id="label-case"),
        pytest.param("style", "  POLITE ", "polite", id="label-whitespace"),
    ],
)
def test_safe_normalizations(field: str, raw_value: str, expected: str) -> None:
    example = parse_record(make_raw(**{field: raw_value}))
    assert getattr(example, field) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Thanks so much 🙏", id="emoji"),
        pytest.param("\U0001f468\u200d\U0001f469\u200d\U0001f467 family", id="emoji-zwj-sequence"),
        pytest.param("कृपया रिपोर्ट भेजें", id="hindi"),
        pytest.param("報告書を送ってください。", id="japanese"),
        pytest.param("می\u200cخواهم", id="persian-zwnj"),
        pytest.param("Name:\tAsha\nTeam:  ML", id="inner-tab-newline-double-space"),
    ],
)
def test_text_is_preserved_exactly(text: str) -> None:
    assert parse_record(make_raw(source=text)).source == text


# --- Rejected records ---------------------------------------------------------------------


@pytest.mark.parametrize("field", FIELD_NAMES)
def test_missing_field_is_rejected(field: str) -> None:
    raw = make_raw()
    del raw[field]
    with pytest.raises(ValidationError) as caught:
        parse_record(raw)
    assert problem_codes(caught.value) == {(field, ErrorCode.MISSING)}


@pytest.mark.parametrize(
    ("overrides", "field", "code"),
    [
        pytest.param({"source": None}, "source", ErrorCode.WRONG_TYPE, id="null-source"),
        pytest.param({"source": 123}, "source", ErrorCode.WRONG_TYPE, id="number-source"),
        pytest.param({"id": 1}, "id", ErrorCode.WRONG_TYPE, id="number-id"),
        pytest.param({"tone": ["professional"]}, "tone", ErrorCode.WRONG_TYPE, id="list-label"),
        pytest.param({"source": ""}, "source", ErrorCode.BLANK, id="empty-source"),
        pytest.param({"target": " \n\t "}, "target", ErrorCode.BLANK, id="whitespace-target"),
        pytest.param({"source": "\u200b"}, "source", ErrorCode.BLANK, id="only-invisible"),
        pytest.param({"style": "  "}, "style", ErrorCode.BLANK, id="blank-label"),
        pytest.param({"tone": "sarcastic"}, "tone", ErrorCode.UNKNOWN_LABEL, id="unknown-tone"),
        pytest.param({"task": "re-write"}, "task", ErrorCode.UNKNOWN_LABEL, id="near-miss-task"),
        pytest.param(
            {"source": "send\x00it"}, "source", ErrorCode.CONTROL_CHARACTER, id="nul-byte"
        ),
        pytest.param(
            {"target": "\x1b[31mred\x1b[0m"}, "target", ErrorCode.CONTROL_CHARACTER, id="ansi"
        ),
        pytest.param({"id": ""}, "id", ErrorCode.INVALID_ID, id="empty-id"),
        pytest.param({"id": " example_001"}, "id", ErrorCode.INVALID_ID, id="id-leading-space"),
        pytest.param({"id": "example_001\n"}, "id", ErrorCode.INVALID_ID, id="id-trailing-newline"),
        pytest.param({"id": "example 001"}, "id", ErrorCode.INVALID_ID, id="id-inner-space"),
        pytest.param({"id": "_example"}, "id", ErrorCode.INVALID_ID, id="id-leading-underscore"),
        pytest.param({"id": "例_001"}, "id", ErrorCode.INVALID_ID, id="id-non-ascii"),
        pytest.param({"id": "a" * 129}, "id", ErrorCode.INVALID_ID, id="id-too-long"),
        pytest.param({"tonne": "formal"}, "tonne", ErrorCode.UNKNOWN_FIELD, id="typo-field"),
    ],
)
def test_invalid_value_is_rejected(
    overrides: dict[str, object], field: str, code: ErrorCode
) -> None:
    with pytest.raises(ValidationError) as caught:
        parse_record(make_raw(**overrides))
    assert problem_codes(caught.value) == {(field, code)}


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(None, id="null"),
        pytest.param(42, id="number"),
        pytest.param("send me report asap", id="string"),
        pytest.param(["example_001", "send me report asap"], id="list"),
    ],
)
def test_non_object_is_rejected(raw: object) -> None:
    with pytest.raises(ValidationError) as caught:
        parse_record(raw)
    assert problem_codes(caught.value) == {(None, ErrorCode.NOT_A_RECORD)}


def test_every_problem_in_a_record_is_reported_at_once() -> None:
    raw = make_raw(source="   ", tone="sarcastic", extra="x")
    del raw["target"]
    with pytest.raises(ValidationError) as caught:
        parse_record(raw)
    assert problem_codes(caught.value) == {
        ("extra", ErrorCode.UNKNOWN_FIELD),
        ("source", ErrorCode.BLANK),
        ("tone", ErrorCode.UNKNOWN_LABEL),
        ("target", ErrorCode.MISSING),
    }


# --- Collections of records ---------------------------------------------------------------


def test_parse_records_keeps_input_order() -> None:
    examples = parse_records([make_raw(id="b"), make_raw(id="a")])
    assert [example.id for example in examples] == ["b", "a"]


def test_parse_records_accepts_a_generator() -> None:
    raws = (make_raw(id=f"example_{i}") for i in range(3))
    assert len(parse_records(raws)) == 3


def test_parse_records_of_empty_input_is_empty() -> None:
    assert parse_records([]) == []


def test_duplicate_id_is_reported_on_the_later_record() -> None:
    raws = [
        make_raw(id="example_001"),
        make_raw(id="example_002"),
        make_raw(id="example_001", source="different text, same id"),
    ]
    with pytest.raises(ValidationError) as caught:
        parse_records(raws)
    [problem] = caught.value.problems
    assert (problem.index, problem.field, problem.code) == (2, "id", ErrorCode.DUPLICATE_ID)
    assert "record 0" in problem.message


def test_ids_differing_only_in_case_are_distinct() -> None:
    assert len(parse_records([make_raw(id="Example_001"), make_raw(id="example_001")])) == 2


def test_one_bad_record_fails_the_whole_collection() -> None:
    raws = [
        make_raw(id="ok_1"),
        make_raw(id="bad_1", tone="sarcastic"),
        make_raw(id="ok_2"),
        make_raw(id="bad_2", target=""),
    ]
    with pytest.raises(ValidationError) as caught:
        parse_records(raws)
    assert {(p.index, p.code) for p in caught.value.problems} == {
        (1, ErrorCode.UNKNOWN_LABEL),
        (3, ErrorCode.BLANK),
    }


def test_a_single_record_instead_of_a_collection_is_a_type_error() -> None:
    # Iterating a dict yields its keys, which would produce six confusing "not a record" errors.
    with pytest.raises(TypeError, match="iterable of records"):
        parse_records(make_raw())


def test_error_message_names_record_field_and_code() -> None:
    with pytest.raises(ValidationError) as caught:
        parse_records([make_raw(), make_raw(id="example_002", tone="sarcastic")])
    message = str(caught.value)
    assert message.startswith("record 1, field 'tone': 'sarcastic' is not one of ")
    assert message.endswith("[unknown_label]")


def test_long_error_message_is_truncated_but_problems_are_kept() -> None:
    raws = [make_raw(id=f"example_{i}", source="") for i in range(25)]
    with pytest.raises(ValidationError) as caught:
        parse_records(raws)
    assert len(caught.value.problems) == 25
    assert str(caught.value).splitlines()[-1] == "... and 5 more"
