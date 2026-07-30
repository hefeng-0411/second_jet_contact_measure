"""Aggregate physical Protocol 5 A6000 end-to-end validation reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    values = [json.loads(Path(path).read_text()) for path in args.reports]
    world_sizes = sorted(value["world_size"] for value in values)
    if world_sizes != [2, 3, 4]:
        raise RuntimeError("physical validation requires exactly 2, 3, and 4 GPUs")
    for value in values:
        if (
            value.get("status") != "passed"
            or value.get("final_state") != "RUN_COMPLETE"
            or value.get("resume", {}).get("status") != "passed"
            or value.get("extraction", {}).get("status") != "passed"
            or value.get("device_name") != "NVIDIA RTX A6000"
        ):
            raise RuntimeError("an A6000 end-to-end validation report failed")
        if value["extraction"]["mesh_vertices"] <= 0:
            raise RuntimeError("mesh extraction produced no vertices")
        for manifold in ("eval_70", "eval_90"):
            if value["metrics"][manifold]["lpips_status"] != "measured":
                raise RuntimeError("a required LPIPS measurement is unavailable")
    report = {
        "status": "passed",
        "device_name": "NVIDIA RTX A6000",
        "world_sizes": world_sizes,
        "pipeline": [
            "P1 physical UID load",
            "P2 tensor-ring initialization",
            "P3 implicit forward and adjoint",
            "P4 direct NCCL communication",
            "Protocol 5 optimizer commit",
            "atomic checkpoint",
            "strict resume",
            "independent-manifold evaluation",
            "asset extraction",
        ],
        "runs": values,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": "passed",
                "world_sizes": world_sizes,
                "report": str(path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
