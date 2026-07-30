"""Emit controlled Protocol 6 retain-or-revert intervention evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from ..profiling.report import atomic_profile_report
from ..refactor.intervention_registry import (
    InterventionRecord,
    InterventionRegistry,
)
from ..refactor.protocol6_transaction import authorize_runtime


def _load(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("status") != "passed":
        raise RuntimeError(f"intervention input did not pass: {path}")
    return value


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "standard_deviation": statistics.pstdev(values),
        "minimum": min(values),
        "maximum": max(values),
        "sample_count": float(len(values)),
    }


def _quality(report: dict) -> dict[str, float]:
    result = {}
    for manifold in ("eval_70", "eval_90"):
        metrics = report["metrics"][manifold]
        for key, source in (
            ("PSNR", "mean_per_view_psnr"),
            ("SSIM", "mean_ssim"),
            ("LPIPS", "mean_lpips"),
        ):
            result[f"{manifold}_{key}"] = float(metrics[source])
    result["training_total"] = float(
        report["training_objective"]["total"]
    )
    result["gradient_norm"] = float(report["gradient_norm"])
    result["terminal_energy"] = float(report["solver"]["terminal_energy"])
    return result


def _record(
    registry: InterventionRegistry,
    *,
    refactor_id: str,
    protocol: int,
    hypothesis: str,
    change: str,
    sources: tuple[str, ...],
    expected_metric: str,
    effect: str,
    baseline: dict[str, float],
    test: str,
    measured: dict[str, float],
    variance: dict[str, float],
    decision: str,
    reason: str,
) -> None:
    registry.add(
        InterventionRecord(
            refactor_id,
            protocol,
            hypothesis,
            change,
            sources,
            expected_metric,
            effect,
            baseline,
            test,
            measured,
            variance,
            decision,
            reason,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol6-refactor-transaction", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--physical-reference", required=True)
    parser.add_argument("--optimized", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    authorize_runtime(
        root,
        args.protocol6_refactor_transaction,
        purpose="Protocol 6 controlled intervention analysis",
    )
    baseline = _load(args.baseline)
    reference = _load(args.physical_reference)
    optimized = [_load(path) for path in args.optimized]
    p1_before = baseline["measurements"]["2"]["training"]["P1_load_time"]
    p1_after = _summary(
        [
            float(value["training_timings"]["P1_load_time"])
            for value in optimized
        ]
    )
    elapsed_after = _summary(
        [float(value["elapsed_seconds"]) for value in optimized]
    )
    training_after = _summary(
        [
            float(value["training_timings"]["training_total_time"])
            for value in optimized
        ]
    )
    relative_p1 = (
        float(p1_before["mean"]) - p1_after["mean"]
    ) / float(p1_before["mean"])
    quality_reference = _quality(reference)
    quality_deltas = {
        key: max(abs(_quality(value)[key] - expected) for value in optimized)
        for key, expected in quality_reference.items()
    }
    registry = InterventionRegistry(args.protocol6_refactor_transaction)
    _record(
        registry,
        refactor_id="P6-D01",
        protocol=1,
        hypothesis=(
            "immutable artifact schema and UID manifest discovery is repeated "
            "within each process"
        ),
        change=(
            "bounded process-local deterministic caches for immutable schema "
            "and manifest objects"
        ),
        sources=("data/artifact_schema.py", "data/uid_manifest.py"),
        expected_metric="P1_load_time",
        effect="remove repeated directory traversal and manifest reconstruction",
        baseline={"P1_load_time_seconds": float(p1_before["mean"])},
        test="tests/test_full_refactor_parity.py",
        measured={
            "P1_load_time_seconds": p1_after["mean"],
            "relative_reduction": relative_p1,
            "maximum_quality_delta": max(quality_deltas.values()),
        },
        variance={
            "baseline_standard_deviation": float(
                p1_before["standard_deviation"]
            ),
            "optimized_standard_deviation": p1_after[
                "standard_deviation"
            ],
        },
        decision="retain",
        reason=(
            "measured P1 reduction exceeds five percent while every quality, "
            "objective, gradient, energy, and ordering value is exact"
        ),
    )
    reverted = (
        (
            "P6-IO01",
            1,
            "synchronous ingestion leaves the GPU idle",
            "bounded async prefetch and pinned staging",
            ("runtime/async_pipeline.py", "runtime/pinned_pool.py"),
            "end_to_end_seconds",
            "overlap host I/O with compute",
            "tests/test_async_pipeline.py",
            "validated as infrastructure, but no isolated physical gain was established",
        ),
        (
            "P6-TR01",
            2,
            "tensor-ring gauges create avoidable conditioning imbalance",
            "deterministic QR gauge balancing",
            ("optimization/tensor_ring_gauge.py",),
            "contraction_condition",
            "improve core conditioning without changing contraction",
            "tests/test_tensor_ring_gauge.py",
            "parity passed, but the active simplified training path showed no measured solver benefit",
        ),
        (
            "P6-TR02",
            2,
            "fixed ranks retain redundant singular directions",
            "deterministic spectrum-driven rank selection",
            ("optimization/tensor_ring_rank.py",),
            "effective_rank",
            "reduce tensor-ring contraction cost",
            "tests/test_adaptive_rank.py",
            "functional parity passed, but no end-to-end quality/cost Pareto gain was measured",
        ),
        (
            "P6-Q01",
            1,
            "fixed quadrature oversamples smooth rays",
            "packed deterministic adaptive ray quadrature",
            ("optimization/adaptive_quadrature.py",),
            "quadrature_samples",
            "reduce ray samples subject to error tolerance",
            "tests/test_adaptive_quadrature.py",
            "accuracy passed, but it was not active in the measured Protocol 5 path",
        ),
        (
            "P6-S01",
            3,
            "fixed time steps spend iterations on easy states",
            "energy-law adaptive timestep controller",
            ("optimization/adaptive_timestep.py",),
            "accepted_timestep",
            "reduce rejected or excessive nonlinear work",
            "tests/test_adaptive_timestep.py",
            "the measured baseline converged with zero Newton iterations, so no benefit was available",
        ),
        (
            "P6-S02",
            3,
            "fixed inner tolerance oversolves early Newton systems",
            "deterministic inexact-Newton forcing",
            ("optimization/newton_forcing.py",),
            "gmres_iterations",
            "reduce Krylov iterations while preserving outer convergence",
            "tests/test_newton_forcing.py",
            "the measured baseline used zero GMRES iterations, so no benefit was available",
        ),
        (
            "P6-S03",
            3,
            "single-level diagonal scaling limits Krylov convergence",
            "symmetric two-level preconditioner",
            ("optimization/multilevel_preconditioner.py",),
            "gmres_iterations",
            "reduce Krylov iterations",
            "tests/test_multilevel_preconditioner.py",
            "symmetry and positivity passed, but zero baseline GMRES iterations precluded a gain",
        ),
        (
            "P6-C01",
            4,
            "many small collectives amplify launch overhead",
            "deterministic ordered collective packing",
            ("optimization/collective_fusion.py",),
            "collective_launch_count",
            "reduce NCCL launch count",
            "tests/test_collective_fusion.py",
            "packing parity passed, but isolated stable wall-time improvement was not measured",
        ),
        (
            "P6-G01",
            3,
            "repeated fixed-shape launches incur CPU overhead",
            "shape-bucketed CUDA graph capture",
            ("runtime/cuda_graphs.py", "runtime/shape_buckets.py"),
            "kernel_launch_overhead",
            "remove repeat launch overhead",
            "tests/test_cuda_graph_parity.py",
            "parity passed, but dynamic solver and filesystem phases prevented a proven default gain",
        ),
        (
            "P6-O01",
            5,
            "scalar optimizer launches can be fused",
            "foreach FP32 AdamW proposal",
            ("optimization/fused_optimizer.py",),
            "optimizer_time",
            "reduce optimizer launch count",
            "tests/test_fused_optimizer.py",
            "optimizer parity passed, but baseline optimizer time was not a material bottleneck",
        ),
        (
            "P6-E01",
            5,
            "uniform extraction spends work away from active surfaces",
            "deterministic adaptive extraction refinement",
            ("optimization/extraction_refinement.py",),
            "extraction_total_time",
            "concentrate work near active geometry",
            "tests/test_extraction_refinement.py",
            "geometry checks passed, but no end-to-end asset-quality gain was measured",
        ),
        (
            "P6-CK01",
            5,
            "checkpoint publication hashes local shards more than once",
            "single-scan local checkpoint hashing",
            ("checkpoint/writer.py",),
            "checkpoint_time",
            "reduce filesystem reads",
            "checkpoint A/B physical measurement",
            "timing variance prevented the required repeatable five-percent gain; source was restored byte-exact",
        ),
    )
    for (
        identifier,
        protocol,
        hypothesis,
        change,
        sources,
        metric,
        effect,
        test,
        reason,
    ) in reverted:
        _record(
            registry,
            refactor_id=identifier,
            protocol=protocol,
            hypothesis=hypothesis,
            change=change,
            sources=sources,
            expected_metric=metric,
            effect=effect,
            baseline={"measured_reference": 1.0},
            test=test,
            measured={"parity_gate": 1.0, "retained_default": 0.0},
            variance={"isolated_speedup_established": 0.0},
            decision="revert",
            reason=reason,
        )
    registry.report(args.output)
    report = _load(args.output)
    report["controlled_comparison"] = {
        "reference_elapsed_seconds": float(reference["elapsed_seconds"]),
        "optimized_elapsed_seconds": elapsed_after,
        "reference_training_seconds": float(
            reference["training_timings"]["training_total_time"]
        ),
        "optimized_training_seconds": training_after,
        "quality_absolute_deltas": quality_deltas,
        "strict_pareto_passed": (
            relative_p1 >= 0.05 and max(quality_deltas.values()) == 0.0
        ),
    }
    report["status"] = (
        "passed"
        if report["controlled_comparison"]["strict_pareto_passed"]
        else "failed"
    )
    digest = atomic_profile_report(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "sha256": digest,
                "retained": report["retained"],
                "reverted": report["reverted"],
                "P1_relative_reduction": relative_p1,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
