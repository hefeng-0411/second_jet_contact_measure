"""Assemble the final machine-readable Protocol 6 completion report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from ..profiling.report import atomic_profile_report
from ..refactor.protocol6_transaction import authorize_runtime, load_transaction


def _load(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("status") != "passed":
        raise RuntimeError(f"Protocol 6 report input failed: {path}")
    return value


def _hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol6-refactor-transaction", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--interventions", required=True)
    parser.add_argument("--final", required=True)
    parser.add_argument("--build-report", required=True)
    parser.add_argument("--a100-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    authorize_runtime(
        root,
        args.protocol6_refactor_transaction,
        purpose="Protocol 6 final report",
    )
    transaction = load_transaction(root)
    validation = _load(args.validation)
    baseline = _load(args.baseline)
    profile = _load(args.profile)
    interventions = _load(args.interventions)
    final = _load(args.final)
    build = _load(args.build_report)
    a100 = _load(args.a100_audit)
    created = sorted(
        relative
        for relative, record in transaction.modified_files.items()
        if record.get("base_sha256") is None
        and record.get("current_sha256") is not None
    )
    modified = sorted(
        relative
        for relative, record in transaction.modified_files.items()
        if record.get("base_sha256") is not None
        and record.get("current_sha256") is not None
        and record["base_sha256"] != record["current_sha256"]
    )
    removed = sorted(
        relative
        for relative, record in transaction.modified_files.items()
        if record.get("current_sha256") is None
    )
    report = {
        "status": "passed",
        "mode": "strict_deterministic",
        "transaction_id": transaction.transaction_id,
        "baseline_snapshot": {
            "manifest": str(Path(args.baseline).resolve()),
            "sha256": _hash(args.baseline),
            "source_hash_count": len(transaction.base_source_hashes),
            "uid_count": baseline["retained_uid_count"],
        },
        "verified_bottlenecks": profile["verified_bottlenecks"],
        "files_created": created,
        "files_modified": modified,
        "files_removed": removed,
        "algorithmic_refactorings": {
            "retained": interventions["retained"],
            "reverted": interventions["reverted"],
        },
        "tensor_ring_refactor_results": [
            record
            for record in interventions["records"]
            if record["refactor_id"] in {"P6-TR01", "P6-TR02"}
        ],
        "solver_refactor_results": [
            record
            for record in interventions["records"]
            if record["refactor_id"] in {"P6-S01", "P6-S02", "P6-S03"}
        ],
        "data_pipeline_results": {
            "baseline_P1_seconds": validation["performance"][
                "baseline_P1_seconds"
            ],
            "final_P1_seconds": validation["performance"]["final_P1_seconds"],
            "relative_reduction": validation["performance"][
                "P1_relative_reduction"
            ],
            "retained": "P6-D01",
        },
        "memory_results": {
            "training_peak_cuda_bytes": final[
                "training_peak_cuda_bytes_rank0"
            ],
            "pipeline_peak_cuda_bytes": final["peak_cuda_bytes_rank0"],
            "peak_host_memory_bytes": final["training_timings"][
                "peak_host_memory_bytes"
            ],
            "arena_default": "reverted",
        },
        "distributed_communication_results": {
            "P4_seconds": final["training_timings"][
                "P4_communication_time"
            ],
            "collective_fusion_default": "reverted",
        },
        "training_results": {
            "elapsed_seconds": final["training_timings"][
                "training_total_time"
            ],
            "samples_per_second": final["training_timings"][
                "samples_per_second"
            ],
            "objective": final["training_objective"],
            "gradient_norm": final["gradient_norm"],
            "solver": final["solver"],
        },
        "evaluation_results": validation["quality"],
        "asset_extraction_results": {
            **validation["assets"],
            "total_seconds": final["extraction"]["timings"]["total_time"],
        },
        "a6000_scaling_results": {
            "2_gpu_final": final,
            "3_gpu_baseline": baseline["measurements"]["3"],
            "4_gpu_baseline": baseline["measurements"]["4"],
            "final_3_and_4_gpu_status": (
                "not rerun because GPUs 2 and 3 were externally occupied"
            ),
        },
        "a100_migration_audit": a100,
        "regressions_detected": validation["regressions"],
        "interventions_reverted": interventions["reverted"],
        "contract_reconciliation": {
            "protocol1_to_5_byte_preserved": True,
            "protocol6_sha256": validation["contracts"][
                "protocol6_sha256"
            ],
        },
        "build": build,
        "unresolved_defects": [
            (
                "Nsight Compute hardware performance counters are unavailable "
                "under host ERR_NVGPUCTRPERM"
            ),
            (
                "final 3-GPU and 4-GPU reruns were unavailable because GPUs 2 "
                "and 3 were externally occupied"
            ),
        ],
        "validation": validation,
    }
    digest = atomic_profile_report(args.output, report)
    print(
        json.dumps(
            {
                "status": "passed",
                "sha256": digest,
                "created_files": len(created),
                "modified_files": len(modified),
                "removed_files": len(removed),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
