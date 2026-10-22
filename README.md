# ✍️ MiniRewrite

A custom 7.6M-parameter encoder-decoder Transformer, implemented from scratch in PyTorch, that rewrites text according to task, tone, and style instructions.

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces%20Demo-blue)](https://huggingface.co/spaces/siddheshrj/minirewrite-demo)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-yellow)](https://huggingface.co/siddheshrj/minirewrite)

👉 **Try the Live Interactive Demo:** [https://huggingface.co/spaces/siddheshrj/minirewrite-demo](https://huggingface.co/spaces/siddheshrj/minirewrite-demo)  
👉 **Model Weights on Hugging Face:** [https://huggingface.co/siddheshrj/minirewrite](https://huggingface.co/siddheshrj/minirewrite)


**Status:** see [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md).

## Machines

| Machine | Used for | PyTorch build |
|---|---|---|
| Development laptop (Intel graphics, no NVIDIA GPU) | writing code, CPU tests | `cpu` extra |
| Training laptop (RTX 4060 8 GB, 16 GB RAM) | training, GPU tests, memory measurements | `cuda` extra (CUDA 12.6 wheels) |

## Setup

Requires [uv](https://docs.astral.sh/uv/). uv reads `.python-version` and downloads Python 3.12
itself if that version is not installed. On Windows, install uv with:

```
winget install --id=astral-sh.uv -e
```

Development laptop:

```
uv sync --extra cpu
uv run python scripts/check_env.py
```

Training laptop (its `nvidia-smi` should report `CUDA Version: 12.6` or higher; if not, update
the NVIDIA driver):

```
uv sync --extra cuda
uv run python scripts/check_env.py --require-cuda
```

Always pass the extra to `uv sync`. PyTorch is declared only inside the `cpu` and `cuda` extras,
so a plain `uv sync` uninstalls it. For the same reason, add packages with
`uv add <package> --no-sync` followed by `uv sync --extra cpu` (or `cuda`). Never copy `.venv/`
between machines; run `uv sync` on each.

## Training on your data (training laptop)

1. Put all your examples in `data/all.jsonl`, one JSON object per line:
   ```
   {"id": "ex_0001", "source": "send me report asap", "task": "rewrite", "tone": "professional", "style": "polite", "target": "Could you please send me the report as soon as possible?"}
   ```
   Allowed labels: tasks `rewrite` / `shorten` / `simplify`, tones `neutral` / `professional` /
   `casual` / `friendly`, styles `plain` / `polite` / `concise` / `direct`. Every record is
   validated; any problem stops the run with its line number.
2. Split it (deterministic; the same input always lands in the same split):
   ```
   uv run python scripts/split_data.py data/all.jsonl --out data --val 0.1 --test 0.1
   ```
3. Train the tokenizer on the training split only:
   ```
   uv run python scripts/train_tokenizer.py --train data/train.jsonl --vocab-size 8000 --out artifacts/tokenizer
   ```
4. Train (edit `configs/rtx4060.toml` first if needed):
   ```
   uv run python scripts/train.py --config configs/rtx4060.toml
   ```
   Interrupted? Run the same command with `--resume`.
5. Try it:
   ```
   uv run python scripts/generate.py --run runs/rtx4060 --task rewrite --tone professional --style polite "send me report asap"
   ```

Watch `runs/rtx4060/metrics.jsonl`: validation `loss` and `exact_match`, plus
`max_gpu_memory_mib` for memory use. `data/test.jsonl` is not used by training. Keep it for a
final, one-time evaluation.

Smoke test on this laptop with the toy fixture (about a minute on CPU):

```
uv run python scripts/train_tokenizer.py --train tests/fixtures/toy_rewrites.jsonl --vocab-size 400 --out artifacts/toy_tokenizer
uv run python scripts/train.py --config configs/debug.toml
```

## Everyday commands

```
uv run python -m pytest  # all tests; GPU tests are skipped when CUDA is unavailable
uv run ruff check .      # lint
uv run ruff format .     # format
```

`python -m pytest` is used instead of `uv run pytest` because the development laptop blocks the
generated `.venv\Scripts\pytest.exe` launcher ("Access is denied"). Both run the same pytest.

## Layout

```
pyproject.toml     project metadata, dependencies, tool settings
uv.lock            exact versions of every package (commit this)
src/minirewrite/   the package
scripts/           command-line entry points (check_env.py)
tests/unit/        fast, isolated tests
docs/              project status, learning log, design decisions
```

Generated data, tokenizer artifacts, checkpoints, and run logs are kept out of Git
(see `.gitignore`).
