# Design decisions

Each entry records what we chose, what else we considered, and when to reconsider.

## D-001 · uv for Python, environments, and dependencies (2026-10-21)

- **Choice:** uv, with `pyproject.toml` for declared dependencies and a committed `uv.lock`.
- **Alternatives:** venv + pip + `requirements.txt`; conda; Poetry.
- **Why:** development and training happen on different machines. `uv.lock` pins the exact version
  of every package, including indirect ones, so `uv sync` rebuilds the same environment on both.
  uv also installs the Python version named in `.python-version`.
- **Trade-off:** one more tool to learn; the lockfile must be committed and kept current.
- **Revisit if:** the project moves to a platform that standardizes on conda (for example, for
  non-Python CUDA libraries).

## D-002 · PyTorch through mutually exclusive `cpu` / `cuda` extras (2026-10-21)

- **Choice:** torch is declared only inside two extras. `[tool.uv.sources]` routes each extra to
  its own PyTorch index, and `[tool.uv].conflicts` stops both being installed together.
- **Alternatives:** (A) the CUDA build on both machines: simpler config and identical torch
  everywhere, but a much larger download on a machine that has no GPU. (C) Plain `torch` from
  PyPI: on Windows that is CPU-only, so the training laptop would get no GPU support.
- **Why:** the development laptop has no NVIDIA GPU, and you chose B to keep it light.
- **Trade-off:** you must always pass `--extra cpu` or `--extra cuda`. A plain `uv sync` (or a
  `uv add` without `--no-sync`) uninstalls torch. `uv run` does not remove packages, so it is safe.
- **Revisit if:** forgetting the extra keeps causing trouble.

## D-003 · CUDA 12.6 wheels (`cu126`) (2026-10-21)

- **Choice:** torch 2.14.1 from `https://download.pytorch.org/whl/cu126`.
- **Alternatives:** `cu130` and `cu132`, the other CUDA builds published for torch 2.14.1 on Windows
  with Python 3.12 (checked 2026-10-21).
- **Why:** the training laptop's driver version is unknown. CUDA 13.x builds need a driver that
  reports CUDA 13.0 or higher, while 12.6 works with older drivers. The RTX 4060 (compute
  capability 8.9) is supported by all three, and a model this small will not benefit
  measurably from a newer CUDA version.
- **Trade-off:** we miss any newer-CUDA kernel improvements.
- **Revisit if:** `nvidia-smi` shows a 13.x-capable driver *and* we have a measured reason.
  Switching means changing the index URL and re-locking.

## D-004 · `src/` layout with the `uv_build` backend (2026-10-21)

- **Choice:** code lives in `src/minirewrite/`. uv installs it as an editable package.
- **Alternative:** a flat layout (`minirewrite/` at the repository root).
- **Why:** with `src/`, tests import the *installed* package, not whatever folder happens to be the
  current directory. That catches packaging mistakes early. `uv_build` is uv's own lightweight
  build backend and needs no extra configuration for this layout.
- **Trade-off:** slightly deeper paths.

## D-005 · Python 3.12 (2026-10-21)

- **Choice:** `.python-version` = `3.12`, `requires-python = ">=3.12"`.
- **Why:** it was already installed on the development laptop, and torch 2.14.1 has Windows and
  Linux wheels for it.
- **Revisit if:** a dependency we need drops 3.12.

## D-006 · Minimal initial dependencies (2026-10-21)

- **Runtime:** `numpy` (torch warns on every import without it, and TensorBoard will need it), plus
  `torch` via an extra.
- **Development:** `pytest` (tests) and `ruff` (lint and format, rule sets E, W, F, I, B, UP;
  line length 100).
- **Deferred until a stage needs them:** `tokenizers` (Stage 2), `tensorboard` and `safetensors`
  (Stage 6), `pyyaml` (when configuration files appear).

## D-007 · Device-agnostic code; GPU tests skip without CUDA (2026-10-21)

- **Choice:** the device comes from configuration or the command line, never a hard-coded
  `.cuda()`. GPU-only tests use `pytest.mark.skipif(not torch.cuda.is_available())`, and CPU/GPU
  results are compared with tolerances (`torch.testing.assert_close`).
- **Why:** the same code and tests must run on both machines. Floating-point addition is not
  associative, so GPU results legitimately differ from CPU results in the last bits.
- **Trade-off:** a skipped test proves nothing, so GPU tests must actually be run on the training
  laptop.

## D-008 · Generated files stay out of Git (2026-10-21)

- **Choice:** `.gitignore` excludes `.venv/`, `.env*`, the root-level `/data/`, `/artifacts/`,
  `/runs/` and `/checkpoints/`, and weight files (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`).
- **Why:** these files are large, machine-specific, or sensitive. They are regenerated or
  transferred separately.
- **Correction (Stage 1):** the patterns were first written without the leading `/`, so `data/`
  also matched `src/minirewrite/data/`. Anchored patterns match only at the project root.
- **Note:** small hand-made test fixtures live under `tests/`, not `data/`, so they stay in Git.

## D-009 · Parse raw records into an immutable dataclass, by hand (2026-10-21)

- **Choice:** `parse_record(raw) -> RewriteExample` (a frozen, slotted standard-library
  dataclass), with every rule written out by hand. It raises `ValidationError` carrying
  structured `Problem`s, each with a field, an `ErrorCode`, a message, and an optional record index.
- **Alternatives:** pydantic models; JSON Schema with the `jsonschema` library; a dataclass that
  validates itself in `__post_init__`.
- **Why:** "parse, don't validate". Raw data is converted once, at the edge of the system, into a
  type that can only hold valid values, so no later stage re-checks it. Hand-written rules keep
  every decision visible and tested, with no extra dependency. Pydantic converts some input types
  by default, which is a layer of rules you would have to learn separately. Error codes make
  tests and reports independent of the exact message text.
- **Trade-off:** more code than a pydantic model, and nothing stops someone from calling
  `RewriteExample(...)` directly. The docstring says not to; `__post_init__` validation would
  enforce it.
- **Revisit if:** the schema grows many fields or nested structures, or we need a JSON Schema
  for other tools.

## D-010 · Normalize only when meaning cannot change; otherwise reject (2026-10-21)

| Input | Rule | Reason |
|---|---|---|
| Spaces, tabs, or newlines around text (including no-break spaces) | Strip | Never meaningful at the edges |
| Different Unicode encodings of the same character, e.g. "e" + U+0301 vs. U+00E9 | Convert to NFC | They look identical but are different code points, so they would tokenize differently |
| CRLF or CR line endings | Convert to LF | Windows files must not produce different tokens |
| U+200B zero-width space, U+2060 word joiner, U+FEFF byte order mark | Remove | Invisible, no meaning, usually copy-paste residue |
| U+200C / U+200D zero-width non-joiner / joiner | **Keep** | Needed by emoji sequences and scripts such as Persian and Hindi |
| Inner whitespace (double spaces, tabs, newlines) | Keep | May be meaningful (line breaks in messages) |
| Label case and surrounding spaces ("Professional ") | Lowercase, strip | Unambiguous |
| Label variants ("re-write") | Reject | Mapping them would be guessing |
| Missing field, unexpected field, non-string value, JSON null | Reject | Usually a typo or a broken export |
| Blank text after normalization | Reject | Nothing to learn from |
| Control characters other than newline and tab (NUL, ANSI escapes) | Reject | Almost always corruption or an encoding bug; deleting them would hide it |
| ID not matching `[A-Za-z0-9][A-Za-z0-9_.-]{0,127}` | Reject, no stripping | IDs are identifiers; whitespace means a broken export |
| Duplicate ID (exact, case-sensitive) | Reject the later record | Duplicates cause leakage between data splits |
| Source identical to target | **Accept** | Legitimate when the text needs no change |

- **Not handled here:** length limits (measured in tokens, so they belong to Stages 2–3), and
  duplicate *content* under different IDs (belongs to the train/validation/test split, Stage 8).
- **Revisit if:** IDs become file names on Windows, whose file system ignores case. Then
  "Example_001" and "example_001" would collide, and duplicate detection should ignore case.

## D-011 · Provisional label sets (2026-10-21) — kept for now (user confirmed 2026-10-21)

- **Choice:** tasks `rewrite`, `shorten`, `simplify`; tones `neutral`, `professional`,
  `casual`, `friendly`; styles `plain`, `polite`, `concise`, `direct`. Defined as constants in
  `schema.py`.
- **Why provisional:** the real sets depend on the dataset we choose. These cover the example in
  the brief and include a neutral/plain value so every record can fill every control.
- **Trade-off:** once the tokenizer and model are trained, changing a label means retraining both.
- **Revisit:** when the dataset is chosen (agreed), and before Stage 2 if the labels become
  special tokens.

## D-012 · Dataset validation is all or nothing (2026-10-21)

- **Choice:** `parse_records` either returns every example or raises one `ValidationError` with
  the problems of every record. The message lists the first 20; `problems` keeps them all.
- **Alternatives:** stop at the first error; skip invalid records and log them.
- **Why:** stopping at the first error makes fixing a file a slow loop of one fix per run. Skipping
  bad records silently changes the dataset, which breaks the rule "never silently ignore a failure".
- **Known limitation:** a record whose own ID is invalid is not registered, so a later duplicate of
  that ID is reported only after the first problem is fixed.
- **Revisit if:** we deliberately want to drop a known set of bad records. That should then be an
  explicit, counted step, not a default.
