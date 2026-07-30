"""Physical-UID Protocol 5 train→checkpoint→resume→evaluate→extract validation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ..config.paths import PathConfig
from ..config.protocol5 import load_protocol5_config
from ..data.artifact_schema import discover_artifact_schema
from ..data.uid_manifest import build_uid_manifest
from ..orchestration.batch_state import BatchDescriptor
from ..orchestration.lifecycle import atomic_write_json
from ..orchestration.state_machine import RunState
from .evaluate import evaluate_checkpoint
from .extract import extract_reconstruction
from .protocol5_engine import Protocol5Engine
from .reconstruct import reconstruct_checkpoint
from .resume import resume_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--uid")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--protocol6-refactor-transaction")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = replace(
        load_protocol5_config(args.config),
        auto_tune_memory=False,
    )
    run_root = Path(args.run_root)
    engine = Protocol5Engine.create(
        root,
        config,
        protocol6_transaction_id=args.protocol6_refactor_transaction,
    )
    schema = discover_artifact_schema(PathConfig.from_sources().dataset_root)
    manifest = build_uid_manifest(schema)
    uid = args.uid or manifest.entries[0].uid
    schema_hash = hashlib.sha256(
        (str(schema.dataset_physical_root) + "".join(item.uid for item in manifest.entries)).encode()
    ).hexdigest()
    descriptor = BatchDescriptor(
        0,
        0,
        (uid,),
        torch.arange(24, dtype=torch.int64)[None],
        schema_hash,
        engine.machine.contract_hashes,
        505,
    )
    torch.cuda.reset_peak_memory_stats(engine.context.device)
    start = time.perf_counter()
    output = engine.train_step(
        descriptor,
        checkpoint_root=run_root / "checkpoints",
    )
    training_peak_cuda_bytes = int(
        torch.cuda.max_memory_allocated(engine.context.device)
    )
    if dist.is_initialized():
        dist.barrier()
    rank_zero_report = None
    if engine.context.global_rank_zero:
        resume = resume_checkpoint(output.checkpoint)
        reconstruction_path = run_root / "reconstruction" / f"{uid}.pt"
        reconstruct_checkpoint(
            output.checkpoint,
            output=reconstruction_path,
            device=engine.context.device,
        )
        engine.advance(
            RunState.EVALUATION_READY,
            step=output.optimizer_result.optimizer_step,
            cursor=1,
            generation=1,
        )
        metrics = evaluate_checkpoint(
            output.checkpoint,
            output_root=run_root / "evaluation",
            alexnet_parameters=config.lpips_alexnet_parameters,
            lpips_parameters=config.lpips_linear_parameters,
            device=engine.context.device,
            permit_partial_metrics=config.permit_partial_metrics,
            view_microbatch=config.view_microbatch,
            resource_plan=engine.resource_plan.to_dict(),
        )
        engine.advance(
            RunState.EVALUATION_COMPLETE,
            step=output.optimizer_result.optimizer_step,
            cursor=1,
            generation=1,
        )
        engine.advance(
            RunState.EXTRACTION_READY,
            step=output.optimizer_result.optimizer_step,
            cursor=1,
            generation=1,
        )
        extraction = extract_reconstruction(
            reconstruction_path,
            checkpoint=output.checkpoint,
            output_root=run_root / "outputs",
            device=engine.context.device,
            spatial_tile=config.extraction_spatial_tile,
            active_mass_threshold=config.active_mass_threshold,
            contact_confidence_threshold=config.contact_confidence_threshold,
            mesh_threshold=config.mesh_threshold,
        )
        engine.advance(
            RunState.EXTRACTION_COMPLETE,
            step=output.optimizer_result.optimizer_step,
            cursor=1,
            generation=1,
        )
        engine.complete(output.optimizer_result.optimizer_step, 1, 1)
        rank_zero_report = {
            "status": "passed",
            "world_size": config.world_size,
            "device_name": torch.cuda.get_device_name(engine.context.device),
            "UID": uid,
            "checkpoint": str(output.checkpoint),
            "resume": resume,
            "metrics": metrics,
            "extraction": extraction,
            "training_timings": output.timings,
            "training_objective": {
                "terminal": float(output.objective.terminal.detach()),
                "path": float(output.objective.path.detach()),
                "residual": float(output.objective.residual.detach()),
                "chain": float(output.objective.chain.detach()),
                "skew": float(output.objective.skew.detach()),
                "total": float(output.objective.total.detach()),
            },
            "solver": {
                "newton_iterations": [
                    solve.iterations for solve in output.forward.solves
                ],
                "gmres_iterations": [
                    sum(item.gmres_iterations for item in solve.history)
                    for solve in output.forward.solves
                ],
                "accepted_step_sizes": [
                    [item.step_scale for item in solve.history]
                    for solve in output.forward.solves
                ],
                "implicit_residuals": [
                    solve.residual_norm for solve in output.forward.solves
                ],
                "terminal_energy": (
                    float(output.forward.path_energies[-1].detach())
                ),
                "adjoint_residuals": list(
                    output.backward.adjoint_residuals
                ),
            },
            "gradient_norm": output.optimizer_result.gradient_norm,
            "resource_plan": engine.resource_plan.to_dict(),
            "training_peak_cuda_bytes_rank0": training_peak_cuda_bytes,
            "elapsed_seconds": time.perf_counter() - start,
            "peak_cuda_bytes_rank0": int(torch.cuda.max_memory_allocated()),
            "transition_count": len(engine.machine.history),
            "final_state": engine.machine.state.value,
        }
        atomic_write_json(args.report, rank_zero_report)
        atomic_write_json(
            run_root / "run_manifest.json",
            engine.machine.manifest_record(),
        )
        print(json.dumps(rank_zero_report, indent=2, sort_keys=True))
    if dist.is_initialized():
        dist.barrier()
    engine.close()


if __name__ == "__main__":
    main()
