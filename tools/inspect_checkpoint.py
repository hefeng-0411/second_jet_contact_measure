"""Strict checkpoint integrity inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from second_jet_contact_measure.checkpoint.reader import CheckpointReader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    reader = CheckpointReader(checkpoint)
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
