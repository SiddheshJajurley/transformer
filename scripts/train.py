"""Train MiniRewrite from a TOML config.

Usage:
    uv run python scripts/train.py --config configs/rtx4060.toml
    uv run python scripts/train.py --config configs/rtx4060.toml --resume   # continue last.pt
"""

import argparse
import logging
import sys
from pathlib import Path

from minirewrite.training.config import load_config
from minirewrite.training.trainer import train


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MiniRewrite.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue from output_dir/last.pt")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    result = train(load_config(args.config), resume=args.resume)
    print(
        f"finished at step {result.step}: best val loss {result.best_val_loss:.4f}, "
        f"last train loss {result.last_train_loss:.4f}"
        f"{' (stopped early)' if result.stopped_early else ''}\n"
        f"checkpoints and metrics in {result.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
