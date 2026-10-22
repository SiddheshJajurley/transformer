"""Split one validated JSONL dataset into train/val/test files, deterministically.

Each example goes to a split based on a hash of its *source text and controls*, not on random
shuffling. So the same input always lands in the same split, even when the dataset grows, and
duplicate inputs with different IDs can never end up on both sides (a common leakage bug).

Usage:
    uv run python scripts/split_data.py data/all.jsonl --out data --val 0.1 --test 0.1
"""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from minirewrite.data.jsonl import read_jsonl


def split_of(key: str, val_fraction: float, test_fraction: float) -> str:
    # The first 8 bytes of SHA-256, as a number in [0, 1). Stable across machines and Python
    # versions, unlike the built-in hash(), which is randomized per process.
    bucket = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") / 2**64
    if bucket < test_fraction:
        return "test"
    if bucket < test_fraction + val_fraction:
        return "val"
    return "train"


def main() -> int:
    parser = argparse.ArgumentParser(description="Split a JSONL dataset into train/val/test.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--out", type=Path, required=True, help="directory for train/val/test.jsonl"
    )
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()
    if args.val < 0 or args.test < 0 or args.val + args.test >= 1:
        parser.error("--val and --test must be non-negative and sum to less than 1")

    examples = read_jsonl(args.dataset)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for example in examples:
        key = "\t".join((example.source, example.task, example.tone, example.style))
        splits[split_of(key, args.val, args.test)].append(asdict(example))

    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        path = args.out / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{name:5}: {len(records):7} examples -> {path}")
    if not splits["train"] or not splits["val"]:
        print("WARNING: train or val is empty; the dataset is too small for these fractions")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
