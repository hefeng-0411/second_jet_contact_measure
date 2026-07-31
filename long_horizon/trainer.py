"""Production loop over the established Protocol 1–5 numerical engine."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from ..capacity.hardware_discovery import discover_visible_hardware
from ..capacity.oom_recovery import reduce_after_oom
from ..capacity.saturation_search import CapacityProfile
from ..config.paths import PathConfig
from ..data.artifact_schema import discover_artifact_schema
from ..data.uid_manifest import build_uid_manifest
from ..ema.state import EMAState
from ..errors import HardwareTopologyError, ImplicitSolverError
from ..orchestration.lifecycle import atomic_write_json
from ..runtime.evaluate_best import evaluate_long_checkpoint
from ..runtime.extract_best import extract_long_checkpoint
from ..runtime.protocol5_engine import Protocol5Engine, TrainOutput
from ..scheduling.scheduler import LongHorizonScheduler
from ..scheduling.parameter_groups import AdaptiveParameterGroups
from ..validation_async.promotion import PromotionManager
from ..validation_async.queue import ValidationQueue, ValidationRequest
from .checkpoint import load_long_checkpoint, write_long_checkpoint
from .config import LongHorizonConfig
from .convergence import ConvergenceTracker
from .global_stream import GlobalUIDStream
from .early_stopping import MultiMetricEarlyStopping
from .run_state import RunMetadata
from .signal_handler import StopSignal
from .state_machine import LongHorizonStateMachine, LongState
from .trajectory_manifest import TrajectoryWriter


def _parameter_copy(parameters: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in parameters.items()}


def _gradient_copy(parameters: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        name: torch.zeros_like(value) if value.grad is None else value.grad.detach().clone()
        for name, value in parameters.items()
    }


def _update_norm(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    if not before:
        return 0.0
    total = torch.zeros((), dtype=torch.float64, device=next(iter(after.values())).device)
    for name in after:
        total.add_((after[name].detach().double() - before[name].double()).square().sum())
    if dist.is_initialized():
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return math.sqrt(float(total))


def _hardware_matches_family(name: str, capability: tuple[int, int], family: str) -> bool:
    normalized = name.upper()
    if family == "a6000":
        return "A6000" in normalized and capability == (8, 6)
    return ("A100" in normalized or "A800" in normalized) and capability == (8, 0)


class LongHorizonTrainer:
    def __init__(self, root: str | Path, config: LongHorizonConfig) -> None:
        self.root = Path(root).resolve()
        self.config = config
        self.config.validate()
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.run_root = self.root / config.checkpoint_root / config.run_id
        self.checkpoint_root = self.run_root / "checkpoints"
        self.state_path = self.run_root / "run_state.json"
        self.machine = LongHorizonStateMachine()
        self.stop = StopSignal()
        self.stop.install()
        self.hardware = discover_visible_hardware(
            reserve_gib=config.reserve_gib,
            reserve_fraction=config.reserve_fraction,
        )
        if len(self.hardware) != config.world_size:
            raise RuntimeError("visible CUDA device count does not match world_size")
        incompatible = [
            record.name
            for record in self.hardware
            if not _hardware_matches_family(
                record.name,
                record.compute_capability,
                config.device_family,
            )
        ]
        if incompatible:
            expected = "A100/A800" if config.device_family == "a100" else "RTX A6000"
            raise HardwareTopologyError(
                f"profile {config.device_family} requires {expected}; observed {incompatible}. "
                f"Use the train_long_{config.device_family}_*gpu.sh launcher."
            )
        self.machine.transition(LongState.DISCOVER_HARDWARE)
        self.capacity = CapacityProfile(
            config.object_batch_min,
            config.view_microbatch_min,
            config.contact_chunk_min,
            config.prefetch_min,
            config.gradient_accumulation_max,
            config.solver_workspace_min_mib,
        )
        self.machine.transition(LongState.CALIBRATE_VRAM)
        self.engine = Protocol5Engine.create(
            self.root,
            config.protocol5(batch_size=self.capacity.object_batch),
        )
        schema = discover_artifact_schema(PathConfig.from_sources().dataset_root)
        manifest = build_uid_manifest(schema)
        self.uids = tuple(entry.uid for entry in manifest.entries)
        self.stream = GlobalUIDStream(
            self.uids,
            batch_size=self.capacity.object_batch,
            global_seed=config.seed,
        )
        self.machine.transition(LongState.BUILD_GLOBAL_DATA_STREAM)
        self.scheduler = LongHorizonScheduler(
            config.learning_rate,
            config.minimum_learning_rate,
            config.warmup_steps,
            config.cosine_cycle_steps,
            config.cosine_restart_multiplier,
            config.cosine_peak_decay,
            config.lipschitz_factor,
            config.lipschitz_decay,
        )
        self.ema: EMAState | None = None
        self.previous_gradients: dict[str, torch.Tensor] | None = None
        self.parameter_groups = AdaptiveParameterGroups(
            decay=config.parameter_group_decay,
            minimum=config.parameter_group_min_scale,
            maximum=config.parameter_group_max_scale,
        )
        self.early_stopping = MultiMetricEarlyStopping(
            min_steps=config.early_stopping_min_steps,
            patience=config.early_stopping_patience,
            min_relative_improvement=config.early_stopping_min_relative_improvement,
        )
        self.stationary_candidate = False
        self.converged_stop = False
        self.convergence = ConvergenceTracker(
            config.convergence_window,
            config.convergence_energy_slope,
            config.convergence_gradient,
            config.convergence_update,
        )
        self.metadata = RunMetadata(config.run_id)
        self.trajectory = TrajectoryWriter(self.run_root)
        self.promotions = PromotionManager(self.run_root / "promotions") if self.rank == 0 else None
        self.validation = (
            ValidationQueue(self._validate_request, max_pending=config.max_pending_validations)
            if self.rank == 0 and config.mode != "smoke_test"
            else None
        )
        self.last_output: TrainOutput | None = None
        self.latest_checkpoint: Path | None = None
        self.step_times: list[float] = []
        self.memory_history: list[dict] = []
        self.capacity_trials: list[dict] = []
        self.capacity_calibrated = False
        self.solver_recovery_history: list[dict] = []
        self.machine.transition(LongState.RESTORE_OR_INITIALIZE)

    def _validate_request(self, request: ValidationRequest) -> dict:
        output = self.run_root / "validation" / f"step_{request.step:012d}" / "result.json"
        device = torch.device(f"cuda:{self.local_rank}")
        least_priority, _ = torch.cuda.get_stream_priority_range()
        validation_stream = torch.cuda.Stream(device=device, priority=least_priority)
        try:
            with torch.cuda.device(device), torch.cuda.stream(validation_stream):
                report = evaluate_long_checkpoint(
                    request.checkpoint,
                    device=device,
                    permit_partial_metrics=self.config.permit_partial_metrics,
                )
                extraction = extract_long_checkpoint(
                    request.checkpoint,
                    output_root=self.run_root / "validation_assets" / f"step_{request.step:012d}",
                    device=device,
                )
                report["asset_valid"] = bool(extraction["asset_valid"])
                report["mesh_valid"] = bool(extraction["mesh_valid"])
                report["gaussian_covariance_valid"] = bool(
                    extraction["gaussian_covariance_valid"]
                )
            validation_stream.synchronize()
        except (RuntimeError, ValueError, OSError, FloatingPointError) as error:
            report = {
                "completion_status": "FAILED",
                "checkpoint": str(request.checkpoint.resolve()),
                "global_step": request.step,
                "asset_valid": False,
                "validation_error": f"{type(error).__name__}: {error}",
            }
        atomic_write_json(output, report)
        return report

    def restore(self, checkpoint: str | Path) -> None:
        payload = load_long_checkpoint(checkpoint, device="cpu")
        self.engine.restore_training_state(payload["parameters"], payload["optimizer"])
        if "solver_control" in payload:
            self.engine.load_solver_control_state_dict(payload["solver_control"])
        parameters = self.engine.parameter_dict()
        self.ema = EMAState(
            parameters,
            maximum_decay=self.config.ema_max_decay,
            power=self.config.ema_power,
            offset=self.config.ema_offset,
        )
        self.ema.load_state_dict(payload["ema"], parameters)
        self.scheduler.load_state_dict(payload["scheduler"])
        torch.random.set_rng_state(payload["rng_state"])
        if "cuda_rng_state" in payload:
            torch.cuda.set_rng_state(
                payload["cuda_rng_state"],
                device=self.engine.context.device,
            )
        self.previous_gradients = {
            name: value.to(self.engine.context.device)
            for name, value in payload.get("previous_gradients", {}).items()
        } or None
        if "parameter_groups" in payload:
            self.parameter_groups.load_state_dict(payload["parameter_groups"])
        if "early_stopping" in payload:
            self.early_stopping.load_state_dict(payload["early_stopping"])
        if "convergence" in payload:
            self.convergence.load_state_dict(payload["convergence"])
        self.stationary_candidate = bool(payload.get("stationary_candidate", False))
        self.converged_stop = bool(payload.get("converged_stop", False))
        if self.promotions is not None:
            self.promotions.restore(payload.get("best_checkpoints", {}))
        saved_capacity = CapacityProfile(**payload["capacity"])
        self.capacity = saved_capacity
        calibration = payload.get("capacity_calibration", {})
        self.capacity_calibrated = bool(calibration.get("calibrated", True))
        self.capacity_trials = list(calibration.get("trials", []))
        self.memory_history = list(calibration.get("memory_history", []))
        self.stream.batch_size = saved_capacity.object_batch
        self.stream.load_state_dict(payload["stream"])
        self.metadata.global_step = int(payload["global_step"])
        self.metadata.dataset_cursor = self.stream.cursor
        self.metadata.epoch_equivalent = self.stream.cursor // len(self.uids)
        self.metadata.ema_updates = self.ema.updates
        self.metadata.scheduler_step = self.scheduler.step_number
        self.metadata.latest_checkpoint = str(Path(checkpoint).resolve())
        self.metadata.validation_generation = int(payload.get("validation_generation", 0))
        self.machine.global_step = self.metadata.global_step
        self.machine.dataset_cursor = self.stream.cursor
        self.latest_checkpoint = Path(checkpoint)
        if self.validation is not None:
            requests = [
                ValidationRequest(
                    int(item["generation"]),
                    int(item["step"]),
                    Path(item["checkpoint"]),
                )
                for item in payload.get("validation_requests", [])
            ]
            for request in requests:
                self.validation.submit(request)
            # The checkpoint is made immediately before its own interval
            # request is dispatched, so that request cannot be embedded in
            # itself. Reconstruct it deterministically on restart.
            if self.metadata.global_step % self.config.validation_interval == 0:
                current_is_recorded = any(
                    int(record.get("global_step", -1)) == self.metadata.global_step
                    for record in (self.promotions.records.values() if self.promotions else ())
                )
                current_is_queued = any(
                    request.step == self.metadata.global_step for request in requests
                )
                if not current_is_recorded and not current_is_queued:
                    self.metadata.validation_generation += 1
                    self.validation.submit(
                        ValidationRequest(
                            self.metadata.validation_generation,
                            self.metadata.global_step,
                            Path(checkpoint),
                        )
                    )

    def _capacity_after_measurement(
        self,
        peak_bytes: int,
        step_seconds: float,
        valid_contacts: int,
    ) -> None:
        total = self.hardware[self.local_rank].total_bytes
        utilization_value = torch.tensor(
            peak_bytes / max(total, 1),
            dtype=torch.float64,
            device=self.engine.context.device,
        )
        if dist.is_initialized():
            dist.all_reduce(utilization_value, op=dist.ReduceOp.MAX)
        utilization = float(utilization_value)
        elapsed_value = torch.tensor(
            step_seconds,
            dtype=torch.float64,
            device=self.engine.context.device,
        )
        if dist.is_initialized():
            dist.all_reduce(elapsed_value, op=dist.ReduceOp.MAX)
        self.capacity_trials.append(
            {
                "profile": self.capacity.to_dict(),
                "peak_utilization": utilization,
                "step_seconds": float(elapsed_value),
                "valid_contacts": int(valid_contacts),
                "throughput": valid_contacts / max(float(elapsed_value), 1.0e-12),
            }
        )
        if self.capacity_calibrated:
            return
        current = self.capacity
        expandable = (
            current.object_batch < self.config.object_batch_max
            or current.view_microbatch < self.config.view_microbatch_max
            or current.contact_chunk < self.config.contact_chunk_max
            or current.prefetch_depth < self.config.prefetch_max
            or current.gradient_accumulation > self.config.gradient_accumulation_min
            or current.solver_workspace_mib < self.config.solver_workspace_max_mib
        )
        if utilization < self.config.utilization_min and expandable:
            next_batch = min(self.config.object_batch_max, max(current.object_batch + 1, current.object_batch * 2))
            self.capacity = CapacityProfile(
                next_batch,
                min(self.config.view_microbatch_max, max(current.view_microbatch, current.view_microbatch * 2)),
                min(self.config.contact_chunk_max, max(current.contact_chunk, current.contact_chunk * 2)),
                min(self.config.prefetch_max, current.prefetch_depth + 1),
                max(self.config.gradient_accumulation_min, current.gradient_accumulation // 2),
                min(self.config.solver_workspace_max_mib, current.solver_workspace_mib * 2),
            )
            self.stream.batch_size = self.capacity.object_batch
        else:
            feasible = [
                trial
                for trial in self.capacity_trials
                if trial["peak_utilization"] <= self.config.utilization_max
            ]
            if feasible:
                best = max(
                    feasible,
                    key=lambda trial: (
                        trial["throughput"],
                        trial["valid_contacts"],
                        -trial["step_seconds"],
                    ),
                )
                self.capacity = CapacityProfile(**best["profile"])
                self.stream.batch_size = self.capacity.object_batch
            self.capacity_calibrated = True

    def _checkpoint_payload(self, output: TrainOutput) -> dict:
        if self.ema is None or self.engine.optimizer is None:
            raise RuntimeError("cannot checkpoint before optimizer and EMA initialization")
        state = output.forward.terminal_state
        return {
            "parameters": self.engine.parameter_dict(),
            "optimizer": self.engine.optimizer.state_dict(),
            "ema": self.ema.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "stream": self.stream.state_dict(),
            "capacity": self.capacity.to_dict(),
            "solver_control": self.engine.solver_control_state_dict(),
            "capacity_calibration": {
                "calibrated": self.capacity_calibrated,
                "trials": self.capacity_trials,
                "memory_history": self.memory_history,
            },
            "config": asdict(self.config),
            "epoch_equivalent": self.metadata.epoch_equivalent,
            "dataset_cursor": self.stream.cursor,
            "tensor_ring": {
                "ranks": list(state.layout.ranks),
                "padded_ranks": list(state.layout.padded_ranks),
                "gauge_policy": "balanced_then_orthogonally_aligned_before_ema",
            },
            "ray_quadrature": {
                "conditioning_views": 24,
                "contact_chunk": self.capacity.contact_chunk,
                "normalized_chart": "anisotropic_bounding_box_xi",
            },
            "spatial_lattice": {
                "shape": list(state.layout.lattice_shape),
                "dtype": str(state.gx.dtype),
            },
            "terminal": {
                "uids": list(output.initialization.uids),
                "conditioning_view_indices": output.initialization.uids and list(range(24)),
                "gx": state.gx,
                "gn": state.gn,
                "gb": state.gb,
                "ga": state.ga,
                "box_metric": output.initialization.box_metric,
                "validity_mask": output.initialization.validity_mask,
            },
            "rng_state": torch.random.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(self.engine.context.device),
            "previous_gradients": self.previous_gradients or {},
            "parameter_groups": self.parameter_groups.state_dict(),
            "early_stopping": self.early_stopping.state_dict(),
            "convergence": self.convergence.state_dict(),
            "stationary_candidate": self.stationary_candidate,
            "converged_stop": self.converged_stop,
            "best_checkpoints": {} if self.promotions is None else self.promotions.records,
            "validation_generation": self.metadata.validation_generation,
            "validation_requests": (
                [] if self.validation is None else self.validation.snapshot_requests()
            ),
        }

    def checkpoint(self, output: TrainOutput) -> Path:
        if dist.is_initialized():
            dist.barrier()
        path = self.checkpoint_root / f"step_{self.metadata.global_step:012d}"
        if self.rank == 0 and not path.exists():
            path = write_long_checkpoint(
                self.checkpoint_root,
                step=self.metadata.global_step,
                payload=self._checkpoint_payload(output),
            )
        if dist.is_initialized():
            dist.barrier()
        path = self.checkpoint_root / f"step_{self.metadata.global_step:012d}"
        self.latest_checkpoint = path
        self.metadata.latest_checkpoint = str(path.resolve())
        self.metadata.capacity_profile = str((self.run_root / "capacity_history.json").resolve())
        if self.rank == 0:
            self.metadata.write(self.state_path)
        return path

    def _poll_validation(self) -> None:
        if self.validation is None or self.promotions is None:
            return
        for report in self.validation.poll():
            if report.get("completion_status") != "COMMITTED":
                continue
            promoted = self.promotions.consider(report)
            if self.config.early_stopping_enabled:
                self.converged_stop = self.early_stopping.observe(
                    report,
                    stationary_candidate=self.stationary_candidate,
                )
            if "best_energy" in promoted:
                self.metadata.best_energy_checkpoint = report["checkpoint"]
            if "best_apex" in promoted:
                self.metadata.best_apex_checkpoint = report["checkpoint"]
            self.metadata.write(self.state_path)

    def _should_stop(self) -> bool:
        local = torch.tensor(int(self.stop.requested), dtype=torch.int32, device=self.engine.context.device)
        if dist.is_initialized():
            dist.all_reduce(local, op=dist.ReduceOp.MAX)
        if bool(local.item()):
            return True
        if self.converged_stop:
            return True
        return self.config.max_steps > 0 and self.metadata.global_step >= self.config.max_steps

    def _write_capacity_history(self) -> None:
        if self.rank == 0:
            atomic_write_json(
                self.run_root / "capacity_history.json",
                {
                    "hardware": [record.to_dict() for record in self.hardware],
                    "current": self.capacity.to_dict(),
                    "memory": self.memory_history,
                    "empirical_trials": self.capacity_trials,
                    "calibrated": self.capacity_calibrated,
                },
            )

    def run(self) -> dict:
        self.machine.transition(LongState.TRAINING_ACTIVE)
        oom_retries = 0
        solver_retries = 0
        while not self._should_stop():
            descriptor = self.stream.peek()
            before = _parameter_copy(self.engine.parameter_dict())
            attempt_snapshot = self.engine.snapshot_training_state()
            torch.cuda.reset_peak_memory_stats(self.engine.context.device)
            start = time.perf_counter()
            try:
                output = self.engine.train_step(
                    descriptor,
                    checkpoint_root=self.checkpoint_root,
                    write_checkpoint=False,
                    learning_rate=(
                        self.parameter_groups.rates(self.scheduler.rate())
                        if self.config.adaptive_parameter_groups
                        else self.scheduler.rate()
                    ),
                    advance_scheduler=False,
                )
                local_success = torch.ones((), dtype=torch.int32, device=self.engine.context.device)
                recoverable_error = None
            except torch.OutOfMemoryError:
                local_success = torch.zeros((), dtype=torch.int32, device=self.engine.context.device)
                output = None
                attempt_error = None
                recoverable_error = None
            except ImplicitSolverError as error:
                local_success = torch.ones((), dtype=torch.int32, device=self.engine.context.device)
                output = None
                attempt_error = None
                recoverable_error = error
            except (FloatingPointError, RuntimeError) as error:
                local_success = torch.ones((), dtype=torch.int32, device=self.engine.context.device)
                output = None
                attempt_error = error
                recoverable_error = None
            else:
                attempt_error = None
            if dist.is_initialized():
                dist.all_reduce(local_success, op=dist.ReduceOp.MIN)
                numerical_failure = torch.tensor(
                    int(attempt_error is not None),
                    dtype=torch.int32,
                    device=self.engine.context.device,
                )
                dist.all_reduce(numerical_failure, op=dist.ReduceOp.MAX)
                recoverable_failure = torch.tensor(
                    int(recoverable_error is not None),
                    dtype=torch.int32,
                    device=self.engine.context.device,
                )
                dist.all_reduce(recoverable_failure, op=dist.ReduceOp.MAX)
            else:
                numerical_failure = torch.tensor(
                    int(attempt_error is not None),
                    dtype=torch.int32,
                    device=self.engine.context.device,
                )
                recoverable_failure = torch.tensor(
                    int(recoverable_error is not None),
                    dtype=torch.int32,
                    device=self.engine.context.device,
                )
            if bool(numerical_failure.item()):
                self.engine.restore_training_snapshot(attempt_snapshot)
                self.machine.transition(LongState.RUN_BLOCKED)
                if attempt_error is not None:
                    raise attempt_error
                raise RuntimeError("a rank rejected the implicit numerical step")
            if bool(recoverable_failure.item()):
                self.engine.restore_training_snapshot(attempt_snapshot)
                solver_retries += 1
                if solver_retries > self.config.solver_retry_limit:
                    self.machine.transition(LongState.RUN_BLOCKED)
                    raise RuntimeError(
                        "implicit solver recovery exhausted the configured retry budget"
                    )
                try:
                    decision = self.engine.reject_implicit_step()
                except RuntimeError:
                    self.machine.transition(LongState.RUN_BLOCKED)
                    raise
                decision.update(
                    {
                        "dataset_cursor": self.stream.cursor,
                        "global_step": self.metadata.global_step,
                        "retry": solver_retries,
                        "phase": (
                            recoverable_error.phase
                            if recoverable_error is not None
                            else "remote_rank"
                        ),
                        "residual": (
                            recoverable_error.residual
                            if recoverable_error is not None
                            else None
                        ),
                    }
                )
                self.solver_recovery_history.append(decision)
                torch.cuda.empty_cache()
                continue
            if not bool(local_success.item()):
                self.engine.restore_training_snapshot(attempt_snapshot)
                oom_retries += 1
                torch.cuda.empty_cache()
                if oom_retries > self.config.max_oom_retries:
                    self.machine.transition(LongState.RUN_BLOCKED)
                    raise RuntimeError("OOM recovery exhausted the configured retry budget")
                try:
                    self.capacity = reduce_after_oom(self.capacity)
                except RuntimeError:
                    if self.validation is None:
                        self.machine.transition(LongState.RUN_BLOCKED)
                        raise
                    self.validation.close()
                    self.validation = None
                self.stream.batch_size = self.capacity.object_batch
                continue
            assert output is not None
            oom_retries = 0
            solver_retries_for_commit = solver_retries
            timestep_decision = self.engine.accept_implicit_step(output.forward)
            output.timings.update(timestep_decision)
            output.timings["solver_retries"] = solver_retries_for_commit
            solver_retries = 0
            parameters = self.engine.parameter_dict()
            after = _parameter_copy(parameters)
            current_gradients = _gradient_copy(parameters)
            if self.ema is None:
                self.ema = EMAState(
                    parameters,
                    maximum_decay=self.config.ema_max_decay,
                    power=self.config.ema_power,
                    offset=self.config.ema_offset,
                )
            decay = self.ema.update(parameters, committed=True)
            gradient_before = self.previous_gradients or current_gradients
            self.scheduler.advance_after_commit(
                parameter_before=before or after,
                parameter_after=after,
                gradient_before=gradient_before,
                gradient_after=current_gradients,
            )
            self.previous_gradients = current_gradients
            if self.config.adaptive_parameter_groups:
                self.parameter_groups.update(current_gradients)
            self.stream.commit(descriptor)
            self.metadata.global_step += 1
            self.metadata.dataset_cursor = self.stream.cursor
            self.metadata.epoch_equivalent = self.stream.cursor // len(self.uids)
            self.metadata.ema_updates = self.ema.updates
            self.metadata.scheduler_step = self.scheduler.step_number
            self.machine.record_commit(
                global_step=self.metadata.global_step,
                dataset_cursor=self.stream.cursor,
            )
            self.machine.transition(LongState.EMA_UPDATE, committed_boundary=True)
            self.machine.transition(LongState.SCHEDULER_UPDATE, committed_boundary=True)
            elapsed = time.perf_counter() - start
            self.step_times.append(elapsed)
            peak = int(torch.cuda.max_memory_allocated(self.engine.context.device))
            reserved = int(torch.cuda.max_memory_reserved(self.engine.context.device))
            self.memory_history.append(
                {
                    "step": self.metadata.global_step,
                    "allocated_peak": peak,
                    "reserved_peak": reserved,
                    "utilization": peak / self.hardware[self.local_rank].total_bytes,
                    "capacity": self.capacity.to_dict(),
                }
            )
            valid_contacts = (
                int(output.initialization.validity_mask.sum())
                * output.forward.terminal_state.layout.spatial_dimension
            )
            self._capacity_after_measurement(peak, elapsed, valid_contacts)
            update_norm = _update_norm(before, after)
            energy = float(output.forward.path_energies[-1].detach())
            convergence = self.convergence.update(
                energy,
                output.optimizer_result.gradient_norm,
                update_norm,
            )
            self.stationary_candidate = bool(convergence["stationary_candidate"])
            if self.rank == 0:
                self.trajectory.append(
                    {
                        "step": self.metadata.global_step,
                        "epoch_equivalent": self.metadata.epoch_equivalent,
                        "dataset_cursor": self.metadata.dataset_cursor,
                        "training_energy": energy,
                        "gradient_norm": output.optimizer_result.gradient_norm,
                        "update_norm": update_norm,
                        "learning_rate": self.scheduler.rate(),
                        "ema_decay": decay,
                        "valid_observations": int(output.initialization.validity_mask.sum()),
                        "object_batch": len(descriptor.uids),
                        "view_microbatch": self.capacity.view_microbatch,
                        "contact_chunk": self.capacity.contact_chunk,
                        "vram_utilization": peak / self.hardware[self.local_rank].total_bytes,
                        "step_seconds": elapsed,
                        "implicit_residual": float(max(output.forward.residual_squared_norms)),
                        "accepted_time_step": timestep_decision["accepted_time_step"],
                        "next_time_step": timestep_decision["next_time_step"],
                        "timestep_reason": timestep_decision["timestep_reason"],
                        "solver_retries": solver_retries_for_commit,
                        **convergence,
                    }
                )
            self.last_output = output
            checkpoint_due = (
                self.metadata.global_step % self.config.checkpoint_interval == 0
                or self._should_stop()
            )
            if checkpoint_due:
                self.machine.transition(LongState.CHECKPOINT_SNAPSHOT, committed_boundary=True)
                checkpoint = self.checkpoint(output)
                self._write_capacity_history()
                if (
                    self.validation is not None
                    and self.metadata.global_step % self.config.validation_interval == 0
                ):
                    self.metadata.validation_generation += 1
                    self.validation.submit(
                        ValidationRequest(
                            self.metadata.validation_generation,
                            self.metadata.global_step,
                            checkpoint,
                        )
                    )
                    self.machine.transition(LongState.VALIDATION_DISPATCH, committed_boundary=True)
            self._poll_validation()
            if not self._should_stop():
                self.machine.transition(LongState.TRAINING_ACTIVE)
        if self.last_output is None:
            raise RuntimeError("training terminated before a committed step")
        if self.latest_checkpoint is None or int(self.latest_checkpoint.name.split("_")[-1]) != self.metadata.global_step:
            self.machine.transition(LongState.FINAL_CHECKPOINT, committed_boundary=True)
            self.checkpoint(self.last_output)
        if self.validation is not None and self.promotions is not None:
            if self.metadata.global_step % self.config.validation_interval != 0:
                self.metadata.validation_generation += 1
                self.validation.submit(
                    ValidationRequest(
                        self.metadata.validation_generation,
                        self.metadata.global_step,
                        self.latest_checkpoint,
                    )
                )
            for report in self.validation.drain():
                if report.get("completion_status") == "COMMITTED":
                    self.promotions.consider(report)
            self.validation.close()
            if "best_apex" in self.promotions.records:
                record = self.promotions.records["best_apex"]
                self.metadata.best_apex_checkpoint = record["checkpoint"]
            if "best_energy" in self.promotions.records:
                self.metadata.best_energy_checkpoint = self.promotions.records["best_energy"]["checkpoint"]
            self.metadata.write(self.state_path)
        self.machine.transition(LongState.RUN_COMPLETE)
        steady = self.step_times[1:] if len(self.step_times) > 1 else self.step_times
        summary = {
            "mode": self.config.mode,
            "production_label": "NON_PRODUCTION" if self.config.mode == "smoke_test" else "PRODUCTION",
            "committed_steps": self.metadata.global_step,
            "dataset_cursor": self.metadata.dataset_cursor,
            "epoch_equivalent": self.metadata.epoch_equivalent,
            "latest_checkpoint": str(self.latest_checkpoint),
            "capacity": self.capacity.to_dict(),
            "mean_step_seconds": statistics.fmean(steady),
            "median_step_seconds": statistics.median(steady),
            "committed_steps_per_hour": 3600 / statistics.fmean(steady),
            "memory_first": self.memory_history[0],
            "memory_final": self.memory_history[-1],
            "best_checkpoints": {} if self.promotions is None else self.promotions.records,
            "solver_control": self.engine.solver_control_state_dict(),
            "solver_recoveries": self.solver_recovery_history,
            "training_strategy": {
                "ema": "commit-aware power-law ramp",
                "scheduler": "precision warmup + cosine warm restarts + Lipschitz ceiling",
                "parameter_groups": self.parameter_groups.state_dict(),
                "early_stopping": self.early_stopping.state_dict(),
                "global_optimum_claimed": False,
            },
            "state": self.machine.state.value,
        }
        if self.rank == 0:
            atomic_write_json(self.run_root / "convergence_summary.json", summary)
        return summary

    def close(self) -> None:
        if self.validation is not None:
            self.validation.close()
        self.engine.close()
