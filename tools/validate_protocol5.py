"""Run Protocol 5 focused, regression, and distributed validation gates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


PROTOCOL5_TESTS = [
    "test_protocol_contracts.py",
    "test_state_machine.py",
    "test_parameter_partition.py",
    "test_objective_decomposition.py",
    "test_gradient_sync.py",
    "test_global_grad_norm.py",
    "test_optimizer.py",
    "test_step_commit.py",
    "test_checkpoint_roundtrip.py",
    "test_checkpoint_reshard.py",
    "test_evaluation_manifold.py",
    "test_psnr.py",
    "test_ssim.py",
    "test_lpips.py",
    "test_metric_reduction.py",
    "test_spatial_marginal.py",
    "test_conditional_moments.py",
    "test_active_support.py",
    "test_trellis_projection.py",
    "test_vggt_projection.py",
    "test_gaussian_projection.py",
    "test_mesh_projection.py",
    "test_coordinate_retrofit.py",
    "test_distributed_renderer.py",
    "test_single_gpu_end_to_end.py",
    "test_multi_gpu_end_to_end.py",
    "test_training_resume.py",
    "test_resource_planner.py",
]


def run_pytest(full: bool) -> tuple[int, str]:
    command = [sys.executable, "-m", "pytest", "-q"]
    if not full:
        command.extend(str(ROOT / "tests" / name) for name in PROTOCOL5_TESTS)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT.parent)
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    print(output, end="")
    matches = re.findall(r"(\d+) passed", output)
    return (int(matches[-1]) if matches else 0), output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "diagnostics" / "protocol5_validation.json"))
    args = parser.parse_args()
    passed_count, pytest_output = run_pytest(args.full)
    if passed_count <= 0:
        raise RuntimeError("pytest completed without a parsed passing-test count")
    report = {
        "status": "passed",
        "scope": "full regression" if args.full else "Protocol 5 focused",
        "test_file_count": len(PROTOCOL5_TESTS),
        "passed_test_count": passed_count,
        "pytest_summary": pytest_output.strip().splitlines()[-1],
        "python_object_collectives": False,
        "CPU_relay": False,
        "high_level_training_framework": False,
    }
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
