"""Tests for reading JSONL dataset files."""

import json
from pathlib import Path

import pytest

from minirewrite.data.jsonl import read_jsonl
from minirewrite.data.schema import ErrorCode, ValidationError

VALID = {
    "id": "a1",
    "source": "send me report asap",
    "task": "rewrite",
    "tone": "professional",
    "style": "polite",
    "target": "Could you please send me the report?",
}


def write_lines(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_reads_the_toy_fixture() -> None:
    examples = read_jsonl(Path(__file__).parents[1] / "fixtures" / "toy_rewrites.jsonl")
    assert [ex.id for ex in examples] == [f"toy_00{i}" for i in range(1, 7)]


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = write_lines(tmp_path / "d.jsonl", ["", json.dumps(VALID), "   "])
    assert len(read_jsonl(path)) == 1


def test_problems_report_file_line_numbers(tmp_path: Path) -> None:
    lines = [
        json.dumps(VALID),  # line 1
        "",  # line 2, blank, skipped
        '{"id": "a2", "source": ',  # line 3, broken JSON
        json.dumps({**VALID, "id": "a4", "tone": "sarcastic"}),  # line 4
        json.dumps(VALID),  # line 5, duplicate of line 1's id
    ]
    with pytest.raises(ValidationError) as caught:
        read_jsonl(write_lines(tmp_path / "d.jsonl", lines))
    messages = [p.message for p in caught.value.problems]
    assert len(messages) == 3
    assert messages[0].startswith("line 3: invalid JSON")
    assert messages[1].startswith("line 4, field 'tone'")
    assert messages[2].startswith("line 5, field 'id'")
    assert {p.code for p in caught.value.problems} == {
        ErrorCode.NOT_A_RECORD,
        ErrorCode.UNKNOWN_LABEL,
        ErrorCode.DUPLICATE_ID,
    }


def test_byte_order_mark_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "bom.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(VALID).encode("utf-8") + b"\n")
    assert read_jsonl(path)[0].id == "a1"


def test_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="dataset file not found"):
        read_jsonl(tmp_path / "nope.jsonl")
