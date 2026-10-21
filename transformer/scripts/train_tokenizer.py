"""Train the shared BPE tokenizer on the TRAINING split only (source and target text).

Usage:
    uv run python scripts/train_tokenizer.py --train data/train.jsonl --vocab-size 8000 \
        --out artifacts/tokenizer
"""

import argparse
import sys
from pathlib import Path

from minirewrite.data.jsonl import read_jsonl
from minirewrite.tokenizer.tokenizer import RewriteTokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the shared byte-level BPE tokenizer.")
    parser.add_argument("--train", type=Path, required=True, help="training-split JSONL file")
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args()

    examples = read_jsonl(args.train)
    texts = [text for example in examples for text in (example.source, example.target)]
    tokenizer = RewriteTokenizer.train(texts, args.vocab_size)
    path = tokenizer.save(args.out)

    tokens = sum(len(tokenizer.encode_text(text)) for text in texts)
    words = sum(len(text.split()) for text in texts)
    print(f"saved {path}  (vocabulary {tokenizer.vocab_size}, requested {args.vocab_size})")
    print(f"{len(texts)} texts, {tokens} tokens, {tokens / max(words, 1):.2f} tokens per word")
    if tokenizer.vocab_size < args.vocab_size:
        print("note: the data had too few distinct patterns to fill the requested vocabulary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
