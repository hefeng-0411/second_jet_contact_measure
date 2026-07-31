"""Inspect the core-focused long-horizon wheel and Ampere CUDA targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--extension", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    wheel = Path(args.wheel).resolve()
    extension = Path(args.extension).resolve()
    if not wheel.is_file() or not extension.is_file():
        raise FileNotFoundError("release wheel or CUDA extension is missing")
    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
    required_fragments = (
        "contracts/protocol5_contract.json",
        "configs/a6000_2gpu.yaml",
        "configs/a100_4gpu.yaml",
        "runtime/validate_end_to_end.py",
        "training/trainer.py",
        "checkpoint/reader.py",
        "evaluation/evaluator.py",
        "extraction/exporter.py",
        "long_horizon/trainer.py",
        "long_horizon/checkpoint.py",
        "capacity/oom_recovery.py",
        "ema/state.py",
        "scheduling/scheduler.py",
        "validation_async/queue.py",
        "runtime/train_long_horizon.py",
        "runtime/evaluate_best.py",
        "runtime/extract_best.py",
        "configs/protocol7/a6000_2gpu_long.yaml",
        "configs/protocol7/a100_4gpu_long.yaml",
        "scripts/train_long_a6000_2gpu.sh",
        "scripts/resume_long_horizon.sh",
    )
    missing = [
        fragment
        for fragment in required_fragments
        if not any(name.endswith(fragment) for name in members)
    ]
    cubins = subprocess.run(
        ["cuobjdump", "--list-elf", str(extension)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    sm80 = "sm_80" in cubins
    sm86 = "sm_86" in cubins
    if missing or not (sm80 and sm86):
        raise RuntimeError("release build audit failed")
    report = {
        "status": "passed",
        "wheel": str(wheel),
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "wheel_bytes": wheel.stat().st_size,
        "wheel_member_count": len(members),
        "required_core_and_long_horizon_members_present": True,
        "extension": str(extension),
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "sm_80": sm80,
        "sm_86": sm86,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
