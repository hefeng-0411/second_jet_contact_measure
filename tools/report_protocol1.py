"""Print the persisted Protocol 1 execution ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.diagnostics.protocol_state import hash_file, read_state


def main() -> int:
    """Read, validate, hash, and print the authoritative execution ledger."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    arguments = parser.parse_args()
    paths = PathConfig.from_sources(config_file=arguments.config)
    ledger = paths.engine_root / "EXECUTION_STATE.json"
    state = read_state(ledger)
    print(
        json.dumps(
            {"ledger": str(ledger), "sha256": hash_file(ledger), "state": state},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
