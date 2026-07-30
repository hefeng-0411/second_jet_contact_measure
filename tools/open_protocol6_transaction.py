"""Inspect the already-open controlled Protocol 6 transaction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..refactor.protocol6_transaction import (
    load_transaction,
    verify_transaction_scope,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol6-refactor-transaction", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    transaction = load_transaction(root)
    if transaction.transaction_id != args.protocol6_refactor_transaction:
        raise RuntimeError("Protocol 6 transaction identifier mismatch")
    print(
        json.dumps(
            {
                "status": transaction.state,
                "transaction_id": transaction.transaction_id,
                "scope": verify_transaction_scope(root, transaction),
                "rollback_manifest": transaction.rollback_manifest,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
