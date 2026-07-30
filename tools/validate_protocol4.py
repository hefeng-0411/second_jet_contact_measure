"""Launch and validate Protocol 4 on all available A6000 configurations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _run(world_size: int, devices: list[str], extra: list[str] | None = None) -> dict:
    output = ROOT / "diagnostics" / f"protocol4_{world_size}gpu_validation.json"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={world_size}",
        "-m",
        "second_jet_contact_measure.tools.distributed_protocol4_worker",
        "--config",
        str(ROOT / "configs" / f"a6000_{world_size}gpu.yaml"),
        "--output",
        str(output),
    ]
    if extra:
        command.extend(extra)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:world_size])
    environment["PYTHONPATH"] = str(ROOT.parent) + (
        ":" + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    subprocess.run(command, cwd=ROOT, env=environment, check=True)
    return json.loads(output.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="0,1,2,3")
    args = parser.parse_args()
    devices = args.devices.split(",")
    if len(devices) < 4:
        raise RuntimeError("complete Protocol 4 validation requires four visible GPUs")
    checkpoint = ROOT / "diagnostics" / "protocol4_reshard_checkpoint.pt"
    reports = {
        "2": _run(2, devices, ["--checkpoint", str(checkpoint)]),
        "3": _run(
            3,
            devices,
            ["--checkpoint", str(checkpoint), "--checkpoint-load-only"],
        ),
        "4": _run(4, devices),
    }
    failures: list[str] = []
    for size, report in reports.items():
        for key in (
            "halo_error",
            "contact_owner_error",
            "view_reduction_error",
            "global_core_error",
            "energy_relative",
            "variation_error",
            "gmres_error",
            "F_plus_error",
            "implicit_step_error",
            "view_replica_error",
            "checkpoint_error",
        ):
            if report[key] >= 1.0e-5:
                failures.append(f"{size}gpu:{key}={report[key]}")
        if report["adjoint_residual"] >= 1.0e-6:
            failures.append(f"{size}gpu:adjoint_residual={report['adjoint_residual']}")
        if not report["gmres_converged"] or not report["newton_converged"]:
            failures.append(f"{size}gpu:distributed solver did not converge")
    source = "\n".join(
        path.read_text()
        for folder in ("distributed", "runtime")
        for path in (ROOT / folder).glob("*.py")
    )
    prohibited = ("FullySharded", "DeepSpeed", "rpc.", "all_gather_object", "broadcast_object")
    for token in prohibited:
        if token in source:
            failures.append(f"prohibited distributed token: {token}")
    contract_hashes = {}
    for number in range(1, 5):
        path = ROOT / "contracts" / f"protocol{number}_contract.json"
        contract_hashes[str(number)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {
        "status": "passed" if not failures else "failed",
        "failures": failures,
        "reports": reports,
        "contract_hashes": contract_hashes,
        "distributed_parity_bound": 1.0e-5,
        "adjoint_bound": 1.0e-6,
        "cpu_relay": False,
        "python_object_collectives": False,
        "protocols_integrated": [1, 2, 3, 4],
    }
    path = ROOT / "diagnostics" / "protocol4_validation.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
