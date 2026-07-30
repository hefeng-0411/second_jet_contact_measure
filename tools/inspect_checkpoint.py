"""Strict checkpoint integrity inspection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from second_jet_contact_measure.checkpoint.reader import CheckpointReader
from second_jet_contact_measure.orchestration.protocol_registry import PRIOR_CONTRACT_HASHES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    root = Path(__file__).resolve().parents[1]
    hashes = dict(PRIOR_CONTRACT_HASHES)
    hashes["5"] = hashlib.sha256(
        (root / "contracts" / "protocol5_contract.json").read_bytes()
    ).hexdigest()
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    reader = CheckpointReader(
        checkpoint,
        expected_contract_hashes=hashes,
        expected_dataset_schema_hash=manifest["dataset_schema_hash"],
    )
    output = {
        "status": "passed",
        "step": reader.manifest["step"],
        "generation": reader.manifest["generation"],
        "world_size": reader.manifest["world_size"],
        "process_grid": reader.manifest["process_grid"],
        "tensor_record_count": len(reader.records),
        "file_count": len(reader.manifest["files"]),
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
