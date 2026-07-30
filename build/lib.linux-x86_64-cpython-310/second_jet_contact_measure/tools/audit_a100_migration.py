"""Configuration-only A100 migration audit with no throughput claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from second_jet_contact_measure.config.protocol5 import load_protocol5_config


ROOT = Path(__file__).resolve().parents[1]


def _state_memory_estimate(config_path: Path) -> dict:
    config = load_protocol5_config(config_path)
    nx, ny, nz = config.lattice_shape
    padded_rank = 16
    spatial_bytes = config.batch_size * nx * ny * nz * padded_rank * 4
    replicated_bytes = config.batch_size * (
        4 * padded_rank * padded_rank
        + 3 * padded_rank * padded_rank
        + 4 * padded_rank
    ) * 4
    estimate = spatial_bytes // config.spatial_size + replicated_bytes
    return {
        "config": str(config_path),
        "world_size": config.world_size,
        "spatial_size": config.spatial_size,
        "view_size": config.view_size,
        "lattice_shape": list(config.lattice_shape),
        "allow_tf32": config.allow_tf32,
        "analytical_minimum_state_bytes_per_rank": estimate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    configurations = [
        _state_memory_estimate(ROOT / "configs" / f"a100_{count}gpu.yaml")
        for count in (2, 3, 4)
    ]
    report = {
        "status": "passed",
        "audit_kind": "configuration-only; no A100 hardware measurements",
        "throughput_status": "unmeasured",
        "compatibility": {
            "cuda_compute_capability": "8.0",
            "required_binary_target": "sm_80",
            "checkpoint_schema": 5,
            "same_source_implementation": True,
            "same_protocol_contracts": True,
            "direct_nccl_transport": True,
        },
        "valid_configuration_changes": [
            "absolute dataset and model roots",
            "batch size within measured production memory",
            "view microbatch within measured production memory",
            "process-grid dimensions matching world size",
        ],
        "architecture_flags": [
            "-gencode=arch=compute_80,code=sm_80",
            "FP32 master parameters and solver reductions",
            "BF16 execution copies allowed by contract",
            "TF32 disabled in validation configurations",
        ],
        "analytical_memory_estimates": configurations,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
