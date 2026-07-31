"""torchrun entrypoint for persistent finite or unbounded optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..long_horizon.config import load_long_horizon_config
from ..long_horizon.trainer import LongHorizonTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = load_long_horizon_config(args.config)
    trainer = LongHorizonTrainer(root, config)
    try:
        if args.resume:
            trainer.restore(args.resume)
        report = trainer.run()
        if trainer.rank == 0:
            print(json.dumps(report, indent=2, sort_keys=True))
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
