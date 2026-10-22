"""Read datasets stored as JSON Lines: one JSON object per line, UTF-8."""

import json
from pathlib import Path

from minirewrite.data.schema import (
    ErrorCode,
    Problem,
    RewriteExample,
    ValidationError,
    parse_records,
)


def read_jsonl(path: str | Path) -> list[RewriteExample]:
    """Load and validate every record in `path`, all or nothing.

    Blank lines are skipped. Problems are reported with 1-based line numbers, because that is
    what an editor shows. Invalid JSON is reported alongside schema problems, not on its own.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset file not found: {path}")

    raws: list[object] = []
    line_numbers: list[int] = []
    problems: list[Problem] = []
    # utf-8-sig: also accepts files that start with a byte order mark (Windows Notepad adds one).
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                raws.append(json.loads(line))
            except json.JSONDecodeError as error:
                message = f"line {line_number}: invalid JSON ({error.msg} at column {error.colno})"
                problems.append(Problem(ErrorCode.NOT_A_RECORD, message))
                continue
            line_numbers.append(line_number)

    try:
        examples = parse_records(raws)
    except ValidationError as error:
        # parse_records counts records from 0; translate that back to file line numbers.
        for problem in error.problems:
            assert problem.index is not None
            where = f"line {line_numbers[problem.index]}"
            field = f", field {problem.field!r}" if problem.field else ""
            problems.append(Problem(problem.code, f"{where}{field}: {problem.message}"))
    if problems:
        raise ValidationError(problems)
    return examples
