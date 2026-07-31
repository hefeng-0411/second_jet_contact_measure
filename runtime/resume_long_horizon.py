"""Explicit resume wrapper for the long-horizon trainer."""

from __future__ import annotations

import argparse
import sys

from .train_long_horizon import main as train_main


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], "--config", args.config, "--resume", args.checkpoint, *remaining]
    train_main()


if __name__ == "__main__":
    main()
