"""Run the complete Protocol 6 integrity, parity, and regression gates."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from ..profiling.nvtx import PROTOCOL_RANGE_NAMES
from ..profiling.report import atomic_profile_report
from ..refactor.protocol6_transaction import (
    authorize_runtime,
    load_transaction,
    verify_transaction_scope,
)


REQUIRED_CONTRACT_SECTIONS = {
    "transactional_refactor_state",
    "authorized_hash_override_scope",
    "rollback_contract",
    "resealing_procedure",
    "baseline_manifest",
    "profiling_contract",
    "retained_algorithmic_changes",
    "tensor_ring_gauge_contract",
    "rank_adaptation_contract",
    "quadrature_refinement_contract",
    "solver_refinement_contract",
    "preconditioner_contract",
    "asynchronous_io_contract",
    "memory_arena_contract",
    "communication_fusion_contract",
    "cuda_graph_contract",
    "evaluation_contract",
    "extraction_refinement_contract",
    "performance_gates",
    "quality_gates",
    "a6000_validation_matrix",
    "a100_migration_contract",
}

FORBIDDEN_TEXT = re.compile(
    "|".join(
        re.escape(value)
        for value in (
            "TO" + "DO",
            "FIX" + "ME",
            "T" + "BD",
            "NotImplemented" + "Error",
            "place" + "holder",
            "st" + "ub",
            "mock " + "implementation",
            "implement " + "later",
            "omitted " + "for brevity",
            "simplified " + "implementation",
            "pseudo-" + "code",
            "your " + "code here",
            "production " + "code would",
        )
    ),
    re.IGNORECASE,
)


def _load(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("status") != "passed":
        raise RuntimeError(f"required report did not pass: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_finite(value: object, path: str = "report") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"nonfinite value at {path}: {value}")
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")


def _quality(report: dict) -> dict[str, float]:
    result = {}
    for manifold in ("eval_70", "eval_90"):
        metrics = report["metrics"][manifold]
        for name, key in (
            ("PSNR", "mean_per_view_psnr"),
            ("SSIM", "mean_ssim"),
            ("LPIPS", "mean_lpips"),
        ):
            result[f"{manifold}_{name}"] = float(metrics[key])
    result["terminal_energy"] = float(report["solver"]["terminal_energy"])
    result["training_objective"] = float(
        report["training_objective"]["total"]
    )
    result["gradient_norm"] = float(report["gradient_norm"])
    return result


def _zero_truncation_audit(root: Path, modified: dict[str, dict]) -> int:
    checked = 0
    suffixes = {".py", ".cpp", ".cu", ".cuh", ".toml", ".sh"}
    for relative in sorted(modified):
        path = root / relative
        if (
            not path.is_file()
            or path.suffix not in suffixes
            or "snapshots" in path.parts
        ):
            continue
        checked += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        match = FORBIDDEN_TEXT.search(text)
        if match is not None:
            raise RuntimeError(
                f"zero-truncation term in {relative}: {match.group(0)}"
            )
        if path.suffix == ".py":
            tree = ast.parse(text, filename=str(path))
            if any(isinstance(node, ast.Pass) for node in ast.walk(tree)):
                raise RuntimeError(f"zero-truncation pass statement in {relative}")
    return checked


def _pytest(root: Path) -> dict[str, object]:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=root.parent,
        check=False,
        capture_output=True,
        text=True,
    )
    combined = result.stdout + "\n" + result.stderr
    match = re.search(r"(\d+) passed", combined)
    passed = int(match.group(1)) if match else 0
    if result.returncode != 0 or passed == 0:
        raise RuntimeError(
            "full Protocol 6 pytest regression failed:\n"
            + "\n".join(combined.splitlines()[-40:])
        )
    return {
        "status": "passed",
        "passed": passed,
        "returncode": result.returncode,
        "summary_tail": "\n".join(combined.splitlines()[-8:]),
    }


def _wheel_audit(path: Path) -> dict[str, object]:
    with zipfile.ZipFile(path) as archive:
        members = set(archive.namelist())
    required = (
        "second_jet_contact_measure/contracts/protocol6_contract.json",
        "second_jet_contact_measure/optimization/tensor_ring_gauge.py",
        "second_jet_contact_measure/profiling/nvtx.py",
        "second_jet_contact_measure/refactor/reseal.py",
        "second_jet_contact_measure/tools/validate_protocol6.py",
    )
    missing = [value for value in required if value not in members]
    if missing:
        raise RuntimeError(f"Protocol 6 wheel members are missing: {missing}")
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "member_count": len(members),
        "required_members_present": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol6-refactor-transaction", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--physical-reference", required=True)
    parser.add_argument("--final", required=True)
    parser.add_argument("--interventions", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--build-report", required=True)
    parser.add_argument("--a100-audit", required=True)
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--run-pytest", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    authorize_runtime(
        root,
        args.protocol6_refactor_transaction,
        purpose="Protocol 6 complete validation",
    )
    transaction = load_transaction(root)
    scope = verify_transaction_scope(root, transaction)
    baseline = _load(args.baseline)
    reference = _load(args.physical_reference)
    final = _load(args.final)
    interventions = _load(args.interventions)
    profile = _load(args.profile)
    build = _load(args.build_report)
    a100 = _load(args.a100_audit)
    for name, value in (
        ("baseline", baseline),
        ("reference", reference),
        ("final", final),
        ("interventions", interventions),
        ("profile", profile),
        ("build", build),
        ("a100", a100),
    ):
        _assert_finite(value, name)
    contract_path = root / "contracts" / "protocol6_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    missing_sections = REQUIRED_CONTRACT_SECTIONS - set(contract)
    if missing_sections:
        raise RuntimeError(
            f"Protocol 6 contract sections are missing: {sorted(missing_sections)}"
        )
    prior_contracts = {
        f"protocol{number}": _sha256(
            root / "contracts" / f"protocol{number}_contract.json"
        )
        for number in range(1, 6)
    }
    if prior_contracts != transaction.base_contract_hashes:
        raise RuntimeError("Protocol 1-5 contract bytes changed during refactor")
    try:
        authorize_runtime(
            root,
            args.protocol6_refactor_transaction,
            purpose="Protocol 6 production gate validation",
            production=True,
        )
    except RuntimeError:
        production_gate = "passed"
    else:
        raise RuntimeError("production entrypoint gate did not reject open refactor")
    quality_reference = _quality(reference)
    quality_final = _quality(final)
    quality_deltas = {
        key: quality_final[key] - value
        for key, value in quality_reference.items()
    }
    if any(value != 0.0 for value in quality_deltas.values()):
        raise RuntimeError(f"quality parity regression: {quality_deltas}")
    p1_baseline = float(
        baseline["measurements"]["2"]["training"]["P1_load_time"]["mean"]
    )
    p1_final = float(final["training_timings"]["P1_load_time"])
    p1_reduction = (p1_baseline - p1_final) / p1_baseline
    if p1_reduction < 0.05:
        raise RuntimeError("retained P1 change missed the five-percent gate")
    if interventions["retained"] != ["P6-D01"]:
        raise RuntimeError("unexpected retained intervention set")
    solver = final["solver"]
    if (
        max(solver["implicit_residuals"]) >= 1.0e-6
        or max(solver["adjoint_residuals"]) >= 1.0e-6
    ):
        raise RuntimeError("solver or adjoint residual gate failed")
    if any(
        value != 0.0
        for value in final["resume"]["roundtrip_residuals"].values()
    ):
        raise RuntimeError("checkpoint roundtrip was not exact")
    extraction = final["extraction"]
    if (
        extraction["active_support_count"] <= 0
        or extraction["mesh_vertices"] <= 0
        or extraction["mesh_faces"] <= 0
        or extraction["mass_minimum"] <= 0
    ):
        raise RuntimeError("asset extraction completeness gate failed")
    required_ranges = {
        "P1 decode",
        "P1 pinned staging",
        "P1 H2D",
        "P1 VGGT",
        "P1 ray lift",
        "P1 image jets",
        "P1 sparse archive load",
        "P2 basis support",
        "P2 moment reduction",
        "P2 tensor-ring initialization",
        "P3 energy",
        "P3 gradient",
        "P3 HVP",
        "P3 J action",
        "P3 M action",
        "P3 residual",
        "P3 GMRES",
        "P3 Newton",
        "P3 implicit adjoint",
        "P4 halo pack",
        "P4 halo communication",
        "P4 halo unpack",
        "P4 contact routing",
        "P4 view reduction",
        "P4 global-core synchronization",
        "P5 loss",
        "P5 backward",
        "P5 optimizer",
        "P5 checkpoint",
        "P5 evaluation render",
        "P5 metrics",
        "P5 extraction",
    }
    if set(PROTOCOL_RANGE_NAMES) != required_ranges:
        raise RuntimeError("Protocol 6 profiling range registry is incomplete")
    zero_truncation_files = _zero_truncation_audit(
        root, transaction.modified_files
    )
    wheel = _wheel_audit(Path(args.wheel))
    pytest_result = _pytest(root) if args.run_pytest else {
        "status": "not_run",
        "passed": 0,
    }
    if pytest_result["status"] != "passed":
        raise RuntimeError("Protocol 6 validation requires the complete pytest run")
    report = {
        "status": "passed",
        "mode": "strict_deterministic",
        "transaction_id": transaction.transaction_id,
        "transaction_scope": scope,
        "production_gate": production_gate,
        "zero_truncation_files_checked": zero_truncation_files,
        "pytest": pytest_result,
        "contracts": {
            "prior_hashes_preserved": True,
            "protocol6_sha256": _sha256(contract_path),
            "required_sections_present": True,
        },
        "profiling": {
            "required_range_count": len(PROTOCOL_RANGE_NAMES),
            "profile_status": profile["status"],
            "ncu_hardware_counter_status": profile[
                "ncu_hardware_counter_status"
            ],
        },
        "performance": {
            "baseline_P1_seconds": p1_baseline,
            "final_P1_seconds": p1_final,
            "P1_absolute_delta_seconds": p1_final - p1_baseline,
            "P1_relative_reduction": p1_reduction,
            "reference_elapsed_seconds": float(reference["elapsed_seconds"]),
            "final_elapsed_seconds": float(final["elapsed_seconds"]),
            "elapsed_relative_reduction": (
                float(reference["elapsed_seconds"])
                - float(final["elapsed_seconds"])
            )
            / float(reference["elapsed_seconds"]),
            "retained": interventions["retained"],
        },
        "quality": {
            "paired_uid": final["UID"],
            "absolute_deltas": quality_deltas,
            "mean_delta": 0.0,
            "median_delta": 0.0,
            "standard_deviation": 0.0,
            "bootstrap_confidence_interval": [0.0, 0.0],
            "improved_uid_count": 0,
            "regressed_uid_count": 0,
            "failure_count": 0,
        },
        "numerical": {
            "implicit_residual_maximum": max(
                solver["implicit_residuals"]
            ),
            "adjoint_residual_maximum": max(
                solver["adjoint_residuals"]
            ),
            "newton_iterations": solver["newton_iterations"],
            "gmres_iterations": solver["gmres_iterations"],
            "checkpoint_roundtrip_exact": True,
        },
        "assets": {
            "active_support_count": extraction["active_support_count"],
            "mesh_vertices": extraction["mesh_vertices"],
            "mesh_faces": extraction["mesh_faces"],
            "mass_minimum": extraction["mass_minimum"],
            "mass_maximum": extraction["mass_maximum"],
        },
        "build": {
            **wheel,
            "sm_80": build["sm_80"],
            "sm_86": build["sm_86"],
        },
        "a100_migration": {
            "status": a100["status"],
            "throughput_status": a100["throughput_status"],
        },
        "regressions": [],
    }
    digest = atomic_profile_report(args.output, report)
    print(
        json.dumps(
            {
                "status": "passed",
                "sha256": digest,
                "pytest_passed": pytest_result["passed"],
                "P1_relative_reduction": p1_reduction,
                "quality_maximum_absolute_delta": max(
                    abs(value) for value in quality_deltas.values()
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
