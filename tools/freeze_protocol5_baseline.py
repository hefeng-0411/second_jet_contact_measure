"""Create the immutable Protocol 5 comparison baseline for Protocol 6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..refactor.baseline_freeze import freeze_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol6-refactor-transaction", required=True)
    parser.add_argument("--report", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = freeze_baseline(
        root,
        args.protocol6_refactor_transaction,
        args.report,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(Path(args.output).resolve()),
                "world_sizes": sorted(result["measurements"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
