"""Rewrite text with a trained model.

Usage:
    uv run python scripts/generate.py --run runs/rtx4060 --task rewrite --tone professional \
        --style polite "send me report asap"
"""

import argparse
import sys
from pathlib import Path

from minirewrite.inference.generate import rewrite
from minirewrite.training.trainer import load_model_for_inference, resolve_device


def main() -> int:
    parser = argparse.ArgumentParser(description="Rewrite text with a trained MiniRewrite model.")
    parser.add_argument("text", nargs="+", help="one or more texts to rewrite")
    parser.add_argument("--run", type=Path, required=True, help="training output directory")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--task", default="rewrite")
    parser.add_argument("--tone", default="neutral")
    parser.add_argument("--style", default="plain")
    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model, tokenizer = load_model_for_inference(
        args.run, resolve_device(args.device), args.checkpoint
    )
    requests = [
        {"source": t, "task": args.task, "tone": args.tone, "style": args.style} for t in args.text
    ]
    for text, output in zip(
        args.text,
        rewrite(model, tokenizer, requests, args.max_source_length, args.max_new_tokens),
        strict=True,
    ):
        print(f"{text}\n  -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
