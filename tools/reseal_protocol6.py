"""CLI for final Protocol 6 integrity resealing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..refactor.reseal import reseal_protocol6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol6-refactor-transaction", required=True)
    parser.add_argument("--validation", action="append", required=True)
    parser.add_argument("--build-artifact", required=True)
    args = parser.parse_args()
    reports = {}
    for item in args.validation:
        name, separator, path = item.partition("=")
        if not separator or not name or not path:
            raise ValueError("validation arguments must use name=path")
        reports[name] = path
    root = Path(__file__).resolve().parents[1]
    print(
        json.dumps(
            reseal_protocol6(
                root,
                args.protocol6_refactor_transaction,
                validation_reports=reports,
                build_artifact=args.build_artifact,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
