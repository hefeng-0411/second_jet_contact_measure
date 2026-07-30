"""CLI for deterministic Protocol 6 rollback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..refactor.rollback import rollback_protocol6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol6-refactor-transaction", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(
        json.dumps(
            rollback_protocol6(
                root, args.protocol6_refactor_transaction
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
