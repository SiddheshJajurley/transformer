# Learning log

## Stage 0 · Environment (2026-10-21)

### Concepts

- **Virtual environment (`.venv/`).** A private copy of the Python packages for one project. The
  global Python on the development laptop already had pytest, ruff, numpy, and about 110 other
  packages. Relying on those means the project only works on machines that happen to have the same
  global packages. `uv run <command>` always runs inside the project's `.venv`.
- **Constraint vs. lock.** `pyproject.toml` says what is *acceptable* (`torch>=2.14.1`).
  `uv.lock` records exactly what was *chosen* (`2.14.1+cpu`, `2.14.1+cu126`, and every indirect
  dependency). The lock is what makes two machines identical.
- **PyTorch builds.** The same torch version comes in different builds: `+cpu`, `+cu126`, and so
  on. `torch.version.cuda` is the CUDA version the build was compiled against (`None` for a CPU
  build). `torch.cuda.is_available()` asks whether a usable GPU and driver exist *right now*.
  You can have a CUDA build with no usable GPU, which is why `check_env.py` reports both.
- **Extras and conflicts.** An extra is an optional group of dependencies (`--extra cpu`).
  Declaring `cpu` and `cuda` as conflicting tells uv to resolve them separately, because both
  provide `torch` from different indexes.
- **`uv sync` is exact, `uv run` is not.** `uv sync` removes anything you didn't ask for in that
  command, so forgetting `--extra cpu` uninstalls torch. `uv run` only adds what's missing.
- **`src/` layout.** Tests import the installed package, so an import that only works by accident
  (because of the current folder) is caught.
- **Device-agnostic code.** The same model code must run on CPU (this laptop) and CUDA (training
  laptop), so the device is a parameter, never hard-coded.

### Math

Floating-point addition is not associative. In float32, numbers near 1e8 are spaced 8 apart, so:

```
(1e8 + 1) - 1e8  =  0     # 1e8 + 1 rounds back to 1e8
(1e8 - 1e8) + 1  =  1
```

A GPU adds the terms of a dot product in a different order than a CPU, so the same matmul can
differ in the last bits. Tests therefore use `torch.testing.assert_close(actual, expected, rtol, atol)`,
which passes when `|actual - expected| <= atol + rtol * |expected|` for every element.

### Tensor shapes

- Matrix multiply: `(m, k) @ (k, n) -> (m, n)`. The inner dimensions must match.
  `test_cuda_matmul_matches_cpu` uses `(64, 32) @ (32, 16) -> (64, 16)`.

### Exercises

Status: not done yet.

1. **Predict, then run.** Without running it, write down what
   `uv run python scripts/check_env.py --require-cuda` prints on the development laptop and its
   exit code. Then run it, followed by `echo $?` (Git Bash) or `$LASTEXITCODE` (PowerShell).
   Why does the script return a non-zero code instead of just printing an error?
2. **Break the environment on purpose.** Run `uv sync` (no extra), then
   `uv run python scripts/check_env.py`, and read the output. Restore with `uv sync --extra cpu`.
   Explain in one sentence why plain `uv sync` removed torch.
3. **Read a failing test.** In `test_cpu_matmul_matches_hand_computed_result`, change `19.0` to
   `20.0`, run `uv run python -m pytest`, and find in the output which element mismatched and by how
   much. Then put it back.

### Questions I still have

- (add yours here)

## Stage 1 · Data contract (2026-10-21)

### Concepts

- **Data contract.** An explicit definition of a valid example: which fields exist, their types,
  allowed values, and what happens to everything else. Without one, every later stage quietly
  makes its own assumptions.
- **Parse, don't validate.** Instead of checking raw data and passing the same raw dict along,
  convert it once into a type (`RewriteExample`) that can only hold valid, normalized values.
  The boundary is `parse_record`; everything after it trusts the type. The idea comes from Alexis
  King's 2019 blog post "Parse, don't validate".
- **Reject vs. normalize.** Normalize only when the meaning cannot change (stripping edges, NFC,
  CRLF to LF). Reject when fixing would mean guessing ("re-write" might mean "rewrite"... or not).
- **Report every problem.** Collecting all problems turns ten fix-and-rerun loops into one.
- **Error codes vs. messages.** Tests assert on `(field, ErrorCode)`, so rewording a message never
  breaks a test, and a report can count "37 records missing target".
- **Immutability.** `frozen=True` means an example cannot be changed after parsing, so it
  cannot silently become invalid later.
- **Mutation testing.** Deliberately break the code and check that some test fails. A test suite
  that passed on its first run has not yet shown it can fail. Our check found one untested rule:
  the order of "remove zero-width spaces" and "strip".

### Unicode, which is most of this stage's edge cases

- A Python `str` is a sequence of **code points**, not of what you see on screen. "é" can be one
  code point (U+00E9) or two ("e" + U+0301 combining acute accent). They look identical, but
  compare as unequal and have lengths 4 vs. 5 for "café". **NFC** composes them into the
  single-code-point form. We verified: before NFC, `==` is `False`.
- Every code point has a **category**. `Cc` = control characters (NUL, ESC, and also newline and
  tab). `Cf` = invisible format characters. Note that `Cf` contains both junk (zero-width space)
  and essential characters (the zero-width joiner U+200D that glues the family emoji together).
  A rule like "delete all Cf" would break emoji and Persian text, which is why we list the three
  removable characters explicitly.
- `str.strip()` removes what `str.isspace()` calls whitespace. That includes the no-break space
  U+00A0, but **not** the zero-width space U+200B, which is category Cf. We verified both.
- Invisible characters in *source code* are a risk too. While Stage 1 was written, escape
  sequences turned into the literal invisible characters in two files. The code still worked,
  but nobody could see what the tests tested. A scan for non-ASCII characters caught it, and the
  files now use visible escapes. (Real attacks exploit the same blindness; search "Trojan Source".)

### Regular expressions

- `re.match` anchors only the start: `re.match("[a-z]+", "abc def")` succeeds on "abc".
- `$` matches at the end **or just before a final newline**:
  `re.match(r"^[a-z_0-9]+$", "example_001\n")` succeeds. We verified this.
- `re.fullmatch` requires the whole string to match. Use it for validation.
- `[A-Za-z0-9]` is explicitly ASCII; `\w` would also accept letters like "例".

### Testing techniques used

- **Builder helper** (`make_raw(**overrides)`): every test starts from one valid record and
  changes only what it is about, so each test shows exactly one rule.
- **`pytest.mark.parametrize` with `pytest.param(..., id=...)`**: one test function, many named
  cases. The rule table in D-010 and the parameter lists mirror each other.
- **`pytest.raises(...) as caught`**: inspect `caught.value.problems` after the error is raised.

### Exercises (Stage 1)

Status: not done yet. Send me your answers and code; I'll review rather than replace them.

1. **Predict, then run (10 min).** For each raw record below, write down: accepted, normalized
   (to what), or rejected (which field, which `ErrorCode`). Then check with
   `uv run python -c "from minirewrite.data.schema import parse_record; print(parse_record({...}))"`.
   Start from the valid record in `make_raw` and change only:
   - a. `"tone": " Friendly"`
   - b. `"task": "Rewrite!"`
   - c. `"id": "example-001"`
   - d. `"source": "Hi\r\n\r\nThanks"`
   - e. `"target": 0`
   - f. the extra field `"Tone": "casual"` (capital T)
2. **Add an optional field, tests first (30–45 min).** Add `origin: str | None` to
   `RewriteExample`: where an example came from (for example "handwritten" or a dataset name).
   This will matter for license tracking. Rules: if absent, `origin` is `None`; if present, it must
   be a non-blank string, normalized like text. First write three tests in `test_schema.py`
   (absent, valid, blank) and watch them fail. Then implement. Hint: `FIELD_NAMES` currently
   means "required", so you will have to separate required from optional fields. Deciding *how*
   is the real exercise.

### Questions I still have

- (add yours here)
