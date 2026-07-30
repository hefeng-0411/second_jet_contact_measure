"""Restore a committed terminal contact state."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ..checkpoint.reader import CheckpointReader
from ..orchestration.protocol_registry import PRIOR_CONTRACT_HASHES
from ..refactor.protocol6_transaction import authorize_runtime


def reconstruct_checkpoint(
    checkpoint: str | Path,
    *,
    output: str | Path,
    device: torch.device | str = "cpu",
) -> Path:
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
    bounds = tuple((0, size) for size in manifest["lattice_shape"])
    gx = reader.spatial_tensor("gx", bounds, device=device)
    global_state = json.loads(
        (checkpoint_path / "global" / "global_state.json").read_text()
    )
    uid = global_state["UIDs"][0]
    gx = gx[0:1].contiguous()
    cores = torch.load(
        checkpoint_path / "objects" / uid / "global_cores.pt",
        map_location=device,
        weights_only=False,
    )
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "UID": uid,
            "gx": gx,
            "gn": cores[0],
            "gb": cores[1],
            "ga": cores[2],
            "lattice_shape": manifest["lattice_shape"],
            "contract_hashes": contract_hashes,
            "coordinate_chart": "anisotropic_bounding_box_xi",
        },
        output_path,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--protocol6-refactor-transaction")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    authorize_runtime(
        root,
        args.protocol6_refactor_transaction,
        purpose="reconstruction entrypoint",
        production=True,
    )
    output = reconstruct_checkpoint(
        args.checkpoint,
        output=args.output,
        device=args.device,
    )
    print(json.dumps({"status": "passed", "output": str(output)}))


if __name__ == "__main__":
    main()
