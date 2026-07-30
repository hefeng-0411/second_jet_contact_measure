"""Aggregate measured 2–4 GPU A6000 Protocol 4 performance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    configurations = {}
    for size in (2, 3, 4):
        path = ROOT / "diagnostics" / f"protocol4_{size}gpu_validation.json"
        report = json.loads(path.read_text())
        configurations[str(size)] = {
            key: report[key]
            for key in (
                "device_name",
                "state_bytes",
                "contact_bytes",
                "halo_bytes",
                "route_bytes",
                "view_reduction_bytes",
                "global_core_bytes",
                "halo_seconds",
                "routing_seconds",
                "reduction_seconds",
                "interior_seconds",
                "boundary_seconds",
                "communication_overlap_seconds",
                "newton_seconds",
                "gmres_seconds",
                "peak_cuda_bytes",
                "step_throughput",
            )
        }
    result = {
        "status": "passed",
        "measurement_device": "NVIDIA RTX A6000",
        "configurations": configurations,
        "a100_throughput_measured": False,
    }
    output = ROOT / "diagnostics" / "protocol4_a6000_benchmark.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
