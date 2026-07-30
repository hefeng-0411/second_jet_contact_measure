"""Shared deterministic Protocol 5 test values."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from second_jet_contact_measure.checkpoint.schema import DataCursor
from second_jet_contact_measure.checkpoint.writer import CheckpointWriter


ROOT = Path(__file__).resolve().parents[1]


def contract_hashes() -> dict[str, str]:
    return {
        str(number): hashlib.sha256(
            (ROOT / "contracts" / f"protocol{number}_contract.json").read_bytes()
        ).hexdigest()
        for number in range(1, 6)
    }


def committed_checkpoint(root: Path) -> Path:
    contracts = {
        str(number): ROOT / "contracts" / f"protocol{number}_contract.json"
        for number in range(1, 6)
    }
    gx = torch.arange(1 * 4 * 4 * 4 * 2, dtype=torch.float32).reshape(1, 4, 4, 4, 2)
    return CheckpointWriter(root).write(
        step=1,
        generation=0,
        rank=0,
        world_size=1,
        g_x=0,
        g_v=0,
        process_grid=(1, 1),
        lattice_shape=(4, 4, 4),
        spatial_bounds=((0, 4), (0, 4), (0, 4)),
        spatial_tensors={"gx": gx},
        global_parameters={"weight": torch.ones(2)},
        optimizer_state={
            "step": 1,
            "first_moments": {"weight": torch.zeros(2)},
            "second_moments": {"weight": torch.zeros(2)},
        },
        scheduler_state={"step_number": 1},
        global_state={"global_step": 1, "UIDs": ["unit"]},
        object_states={
            "unit": {
                "manifest": {"terminal_energy": 1.0},
                "spatial": gx,
                "global_cores": (torch.ones(1), torch.ones(1), torch.ones(1)),
            }
        },
        data_cursor=DataCursor(0, 1, 0, "b" * 64, 7),
        rng_state=torch.random.get_rng_state(),
        contracts=contracts,
        contract_hashes=contract_hashes(),
        dataset_schema_hash="a" * 64,
        source_code_hash_policy={"mode": "test"},
    )
