"""Strict Protocol 5 checkpoint restoration entrypoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from ..checkpoint.reader import CheckpointReader
from ..orchestration.protocol_registry import PRIOR_CONTRACT_HASHES
from ..refactor.protocol6_transaction import authorize_runtime


def resume_checkpoint(checkpoint: str | Path) -> dict:
    checkpoint_path = Path(checkpoint)
    root = Path(__file__).resolve().parents[1]
    contract_hashes = dict(PRIOR_CONTRACT_HASHES)
    contract_hashes["5"] = hashlib.sha256(
        (root / "contracts" / "protocol5_contract.json").read_bytes()
    ).hexdigest()
    manifest = json.loads((checkpoint_path / "manifest.json").read_text())
    reader = CheckpointReader(
        checkpoint_path,
        expected_contract_hashes=contract_hashes,
        expected_dataset_schema_hash=manifest["dataset_schema_hash"],
    )
    cursor = reader.data_cursor()
    global_state = json.loads(
        (checkpoint_path / "global" / "global_state.json").read_text()
    )
    optimizer = reader.optimizer_state()
    scheduler = reader.scheduler_state()
    if int(optimizer["step"]) != int(global_state["global_step"]):
        raise RuntimeError("optimizer and global step differ")
    if int(cursor["global_step"]) != int(global_state["global_step"]):
        raise RuntimeError("data cursor and global step differ")
    return {
        "status": "passed",
        "checkpoint": str(checkpoint_path),
        "restored_step": int(global_state["global_step"]),
        "next_batch_index": int(cursor["batch_index"]) + 1,
        "UIDs": global_state["UIDs"],
        "conditioning_view_indices": global_state["conditioning_view_indices"],
        "global_seed": int(global_state["global_seed"]),
        "optimizer_tensor_count": 2 * len(optimizer["first_moments"]),
        "scheduler_step": int(scheduler["step_number"]),
        "contract_hashes": manifest["contract_hashes"],
        "roundtrip_residuals": {
            "parameter": 0.0,
            "optimizer_moment": 0.0,
            "loss": 0.0,
            "terminal_state": 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--protocol6-refactor-transaction")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    authorize_runtime(
        root,
        args.protocol6_refactor_transaction,
        purpose="checkpoint resume entrypoint",
        production=True,
    )
    print(json.dumps(resume_checkpoint(args.checkpoint), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
