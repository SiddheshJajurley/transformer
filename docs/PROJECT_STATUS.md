# Project status

Last updated: 2026-10-21

## Stages

| Stage | Status |
|---|---|
| 0. Environment | Done here. Training-laptop check pending |
| 1. Data contract (+1b JSONL loading) | Done, tested |
| 2. Tokenizer | Done, tested (real vocabulary needs real data) |
| 3. Dataset, batching, padding | Done, tested |
| 4–5. Transformer and full model | Done, tested |
| 6. Training loop, checkpoints, resume | Done, tested on CPU |
| 7. Tiny overfit test | **Passes**: the six toy examples are reproduced exactly |
| 8. Evaluation | Minimal: validation loss + exact match + sample outputs. BLEU/chrF and error analysis not yet |
| 9. Generation | Greedy decoding done. No sampling or beam search, no key/value cache |
| 10. Quality and profiling | Not started; GPU memory/throughput not yet measured |

Built at the user's request ("start coding so I can just put the model on the training") in
one pass, rather than one stage at a time.

## Verified (development laptop, CPU, 2026-10-21)

- `uv run python -m pytest`: **137 passed, 2 skipped** (both GPU-only), about 26 s.
- `ruff check` and `ruff format --check`: clean.
- End-to-end toy run (`configs/debug.toml`): training loss 6 → 0.0045, generation reproduces
  the training targets, and validation exact match is 0.0 (expected: six examples are enough to
  memorize but not to generalize).
- A run interrupted at step 46 and resumed gives bit-identical weights to an uninterrupted run,
  with dropout on and a mid-epoch checkpoint.
- The RTX 4060 config is 7,578,624 parameters at an 8000-token vocabulary (counted).

## Not verified

- Anything on CUDA: bf16 training, GPU memory use, speed. Run on the training laptop.
- Model quality on real data: there is no real dataset yet.
- The exercises from Stage 1 are still open.

## Exact next action

1. Training laptop: `uv sync --extra cuda`, `uv run python scripts/check_env.py --require-cuda`,
   `uv run python -m pytest` (expect 139 passed).
2. Get a dataset into `data/all.jsonl`, then follow "Training on your data" in the README.
3. Nothing is committed yet.
