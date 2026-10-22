"""The data contract: what a valid MiniRewrite training example looks like.

Raw records (for example, objects decoded from JSON) enter the system only through
`parse_record` and `parse_records`. They return normalized, immutable `RewriteExample` objects,
or raise `ValidationError` listing every problem found. Code after this point can rely on every
example being valid and never has to re-check it.

Policy (docs/DESIGN_DECISIONS.md, D-010):
- Normalized, because the meaning cannot change: surrounding whitespace, Unicode composition
  (NFC), line endings, zero-width spaces, and the letter case of labels.
- Rejected, because fixing them would mean guessing: missing or unexpected fields, non-string
  values, blank text, unknown labels, malformed IDs, control characters, and duplicate IDs.
"""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
try:
    from enum import StrEnum
except ImportError:
    from enum import Enum

    class StrEnum(str, Enum):
        """Python 3.10 compatibility fallback for StrEnum."""
        def __str__(self) -> str:
            return str(self.value)


# Provisional control vocabulary. The real label sets are chosen together with the dataset;
# changing them after training means retraining the tokenizer and the model.
ALLOWED_TASKS = frozenset({"rewrite", "shorten", "simplify"})
ALLOWED_TONES = frozenset({"neutral", "professional", "casual", "friendly"})
ALLOWED_STYLES = frozenset({"plain", "polite", "concise", "direct"})

# 1-128 ASCII characters, starting with a letter or digit. IDs end up in logs and file names,
# so a small, predictable character set avoids quoting and encoding surprises.
_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")

# Invisible characters with no meaning in our text, usually left behind by copy-paste:
# zero-width space, word joiner, and byte order mark. Deliberately NOT removed: U+200C and
# U+200D (zero-width non-joiner and joiner), which emoji sequences and scripts such as Persian
# and Hindi need.
_REMOVE_INVISIBLE = str.maketrans(dict.fromkeys("\u200b\u2060\ufeff"))
_ALLOWED_CONTROL_CHARACTERS = frozenset("\n\t")

# Keeps the exception message readable when a whole file is broken; `problems` keeps them all.
_MAX_PROBLEMS_IN_MESSAGE = 20


class ErrorCode(StrEnum):
    NOT_A_RECORD = "not_a_record"
    MISSING = "missing"
    UNKNOWN_FIELD = "unknown_field"
    WRONG_TYPE = "wrong_type"
    BLANK = "blank"
    UNKNOWN_LABEL = "unknown_label"
    INVALID_ID = "invalid_id"
    CONTROL_CHARACTER = "control_character"
    DUPLICATE_ID = "duplicate_id"


@dataclass(frozen=True, slots=True)
class Problem:
    """One reason a record was rejected."""

    code: ErrorCode
    message: str
    field: str | None = None  # None when the problem is with the record as a whole
    index: int | None = None  # 0-based position of the record in the input to parse_records

    def __str__(self) -> str:
        location = []
        if self.index is not None:
            location.append(f"record {self.index}")
        if self.field is not None:
            location.append(f"field {self.field!r}")
        prefix = f"{', '.join(location)}: " if location else ""
        return f"{prefix}{self.message} [{self.code}]"


class ValidationError(ValueError):
    """Raw data broke the contract. `problems` holds every problem found, not just the first."""

    def __init__(self, problems: Iterable[Problem]) -> None:
        self.problems = tuple(problems)
        lines = [str(problem) for problem in self.problems[:_MAX_PROBLEMS_IN_MESSAGE]]
        hidden = len(self.problems) - len(lines)
        if hidden:
            lines.append(f"... and {hidden} more")
        super().__init__("\n".join(lines))


@dataclass(frozen=True, slots=True)
class RewriteExample:
    """A validated, normalized training example. Create it with `parse_record`, not directly."""

    id: str
    source: str
    task: str
    tone: str
    style: str
    target: str


FIELD_NAMES = tuple(field.name for field in fields(RewriteExample))
_LABELS = {"task": ALLOWED_TASKS, "tone": ALLOWED_TONES, "style": ALLOWED_STYLES}


def normalize_text(value: object, field: str = "text") -> str:
    """Return `value` as clean text, or raise ValidationError.

    Steps, in order: require a string; compose Unicode (NFC); turn CRLF and CR line endings
    into LF; remove zero-width spaces; strip surrounding whitespace; reject the result if it is
    blank or contains control characters other than newline and tab. Inner whitespace is kept.
    """
    text = _require_str(value, field)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_REMOVE_INVISIBLE)
    text = text.strip()
    if not text:
        raise _error(ErrorCode.BLANK, "must contain visible text", field)

    controls = {ch for ch in text if unicodedata.category(ch) == "Cc"}
    controls -= _ALLOWED_CONTROL_CHARACTERS
    if controls:
        listed = ", ".join(f"U+{ord(ch):04X}" for ch in sorted(controls))
        raise _error(ErrorCode.CONTROL_CHARACTER, f"contains control characters {listed}", field)
    return text


def normalize_label(value: object, allowed: frozenset[str], field: str = "label") -> str:
    """Return the label in lowercase if it is one of `allowed`, or raise ValidationError."""
    label = _require_str(value, field).strip().lower()
    if not label:
        raise _error(ErrorCode.BLANK, "must not be blank", field)
    if label not in allowed:
        allowed_list = ", ".join(sorted(allowed))
        raise _error(ErrorCode.UNKNOWN_LABEL, f"{value!r} is not one of {allowed_list}", field)
    return label


def parse_record(raw: object) -> RewriteExample:
    """Turn one raw record into a RewriteExample, or raise ValidationError listing every problem."""
    if not isinstance(raw, Mapping):
        raise _error(
            ErrorCode.NOT_A_RECORD, f"expected an object with fields, got {_type_name(raw)}"
        )

    allowed_fields = ", ".join(FIELD_NAMES)
    problems = [
        Problem(ErrorCode.UNKNOWN_FIELD, f"unexpected field (allowed: {allowed_fields})", str(key))
        for key in sorted(set(raw) - set(FIELD_NAMES), key=str)
    ]
    cleaned: dict[str, str] = {}
    for name in FIELD_NAMES:
        if name not in raw:
            problems.append(Problem(ErrorCode.MISSING, "required field is missing", name))
            continue
        try:
            cleaned[name] = _clean_field(name, raw[name])
        except ValidationError as error:
            problems.extend(error.problems)

    if problems:
        raise ValidationError(problems)
    return RewriteExample(**cleaned)


def parse_records(raws: Iterable[object]) -> list[RewriteExample]:
    """Parse a collection of raw records, all or nothing.

    If any record is invalid, one ValidationError reports the problems of every record, so a
    bad record is never silently dropped. A duplicate ID is reported on the later record. An
    empty input gives an empty list; whether an empty dataset is acceptable is the caller's call.
    """
    if isinstance(raws, str | bytes | Mapping):
        raise TypeError(f"expected an iterable of records, got a single {_type_name(raws)}")

    examples: list[RewriteExample] = []
    problems: list[Problem] = []
    first_index_of_id: dict[str, int] = {}
    for index, raw in enumerate(raws):
        try:
            example = parse_record(raw)
        except ValidationError as error:
            problems.extend(replace(problem, index=index) for problem in error.problems)
            continue
        if example.id in first_index_of_id:
            first = first_index_of_id[example.id]
            message = f"id {example.id!r} is already used by record {first}"
            problems.append(Problem(ErrorCode.DUPLICATE_ID, message, "id", index))
            continue
        first_index_of_id[example.id] = index
        examples.append(example)

    if problems:
        raise ValidationError(problems)
    return examples


def _clean_field(name: str, value: object) -> str:
    if name == "id":
        return _parse_id(value)
    if name in _LABELS:
        return normalize_label(value, _LABELS[name], name)
    return normalize_text(value, name)


def _parse_id(value: object) -> str:
    text = _require_str(value, "id")
    # fullmatch checks the whole string. re.match only anchors the start, and even with a
    # trailing "$" it would accept "example_001\n", because "$" also matches before a final \n.
    if not _ID_PATTERN.fullmatch(text):
        message = (
            f"{text!r} must be 1-128 characters from A-Z, a-z, 0-9, '_', '-', '.', "
            "starting with a letter or digit"
        )
        raise _error(ErrorCode.INVALID_ID, message, "id")
    return text


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise _error(ErrorCode.WRONG_TYPE, f"expected a string, got {_type_name(value)}", field)
    return value


def _type_name(value: object) -> str:
    # Records usually come from JSON, where None is written as null.
    return "null" if value is None else type(value).__name__


def _error(code: ErrorCode, message: str, field: str | None = None) -> ValidationError:
    return ValidationError([Problem(code, message, field)])
