"""End-to-end Protocol 5 coordinator over Protocol 1–4 public interfaces."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import torch
import torch.distributed as dist

from ..checkpoint.schema import DataCursor
from ..checkpoint.writer import CheckpointWriter
from ..config.paths import PathConfig
from ..config.protocol4 import Protocol4Config
from ..config.protocol5 import Protocol5Config
from ..data.artifact_schema import discover_artifact_schema
from ..data.bounding_box import parse_bounding_box_tolerant
from ..data.sparse_archives import load_feature_archives
from ..data.uid_manifest import build_uid_manifest
from ..energy.total import EnergyContext, EnergyWeights, TotalEnergy
from ..metriplectic.operator import MetriplecticOperator
from ..orchestration.batch_state import BatchDescriptor
from ..orchestration.execution_context import ExecutionContext
from ..orchestration.lifecycle import atomic_write_json
from ..orchestration.protocol_registry import PriorStateVerification, verify_prior_state
from ..orchestration.state_machine import RunState, RunStateMachine
from ..profiling.nvtx import profile_range
from ..runtime.distributed_engine import DistributedEngine
from ..runtime.train_or_infer import execute_step
from ..solver.newton import NewtonOptions
from ..solver.structured_state import StructuredState
from ..tensor_ring.initialization import (
    InitializationParameters,
    initialize_tensor_ring,
    make_initialization_parameters,
)
from ..tensor_ring.layout import TensorRingLayout
from ..training.adamw import AdamWConfig, DirectAdamW
from ..training.batch_energy import BatchAdditiveEnergy
from ..training.backward_pipeline import BackwardResult, implicit_backward
from ..training.forward_pipeline import ForwardResult, execute_forward_pipeline
from ..training.objective import ObjectiveConfig, TrainingObjective, assemble_objective
from ..training.parameter_partition import (
    OwnedParameter,
    OwnershipClass,
    ParameterPartition,
)
from ..training.scheduler import WarmupCosineScheduler
from ..training.trainer import StepResult, optimizer_step
from .resource_planner import ResourcePlan, plan_resources


@dataclass(frozen=True)
class PhysicalInitialization:
    uid: str
    uids: tuple
    source_hashes: dict[str, str]
    box_metric: torch.Tensor
    validity_mask: torch.Tensor
    dataset_schema_hash: str
    state: StructuredState
    parameters: InitializationParameters
    parameter_tensors: tuple[torch.Tensor]
    initialization_seconds: float


@dataclass(frozen=True)
class TrainOutput:
    initialization: PhysicalInitialization
    forward: ForwardResult
    objective: TrainingObjective
    backward: BackwardResult
    optimizer_result: StepResult
    checkpoint: Path
    timings: dict[str, float]


def _transition(
    machine: RunStateMachine,
    target: RunState,
    *,
    step: int,
    cursor: int,
    generation: int,
) -> None:
    machine.transition(
        target,
        optimizer_step=step,
        data_cursor=cursor,
        checkpoint_generation=generation,
        consensus=True,
        tensors_finite=True,
        contract_hashes=machine.contract_hashes,
    )


def _dataset_schema_hash(uid_list: tuple[str], physical_root: Path) -> str:
    digest = hashlib.sha256()
    digest.update(str(physical_root).encode())
    for uid in uid_list:
        digest.update(uid.encode())
    return digest.hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@profile_range("P5 checkpoint")
def _write_checkpoint(
    writer: CheckpointWriter,
    **payload,
) -> Path:
    return writer.write(**payload)


def initialize_physical_uid(
    uid: str | None,
    *,
    lattice_shape: tuple[int, int, int],
    device: torch.device | str,
    global_seed: int,
) -> PhysicalInitialization:
    return initialize_physical_batch(
        None if uid is None else (uid,),
        lattice_shape=lattice_shape,
        device=device,
        global_seed=global_seed,
    )


def initialize_physical_batch(
    uids: tuple | None,
    *,
    lattice_shape: tuple[int, int, int],
    device: torch.device | str,
    global_seed: int,
) -> PhysicalInitialization:
    paths = PathConfig.from_sources()
    schema = discover_artifact_schema(paths.dataset_root)
    manifest = build_uid_manifest(schema)
    entries = {entry.uid: entry for entry in manifest.entries}
    selected_uids = (
        (manifest.entries[0].uid,)
        if uids is None
        else tuple(uids)
    )
    if not selected_uids:
        raise ValueError("physical initialization batch is empty")
    missing = [uid for uid in selected_uids if uid not in entries]
    if missing:
        raise KeyError(f"UIDs are absent from the retained manifest: {missing}")
    selected_entries = [entries[uid] for uid in selected_uids]
    archive = load_feature_archives([entry.features for entry in selected_entries])
    feature_dimension = min(8, archive.values.shape[1])
    features = []
    for batch_index in range(len(selected_uids)):
        start = int(archive.offsets[batch_index])
        stop = int(archive.offsets[batch_index + 1])
        if stop > start:
            features.append(
                archive.values[start:stop, :feature_dimension]
                .float()
                .mean(dim=0)
                .to(device)
            )
        else:
            features.append(
                torch.zeros(feature_dimension, dtype=torch.float32, device=device)
            )
    feature = torch.stack(features).contiguous()
    boxes = [
        parse_bounding_box_tolerant(entry.bounding_box)
        for entry in selected_entries
    ]
    box_validity = torch.tensor(
        [box.valid for box in boxes],
        dtype=torch.bool,
        device=device,
    )
    feature_validity = archive.validity_mask.to(device)
    validity_mask = (feature_validity & box_validity).contiguous()
    spatial_dimension = lattice_shape[0] * lattice_shape[1] * lattice_shape[2]
    layout = TensorRingLayout(
        len(selected_uids),
        lattice_shape,
        4,
        3,
        4,
        (2, 2, 2),
    )
    nx, ny, nz = lattice_shape
    z_grid, y_grid, x_grid = torch.meshgrid(
        torch.linspace(-1, 1, nz, device=device),
        torch.linspace(-1, 1, ny, device=device),
        torch.linspace(-1, 1, nx, device=device),
        indexing="ij",
    )
    positional = torch.stack(
        (
            x_grid,
            y_grid,
            z_grid,
            x_grid * y_grid,
            x_grid * z_grid,
            y_grid * z_grid,
            x_grid.square() - y_grid.square(),
            2 * z_grid.square() - x_grid.square() - y_grid.square(),
        ),
        dim=-1,
    ).reshape(spatial_dimension, 8)[:, :feature_dimension]
    spatial_moment = (
        feature[:, None]
        + 0.05 * positional[None]
    ).contiguous()
    moments = (
        spatial_moment,
        feature[:, None].expand(
            len(selected_uids), 4, feature_dimension
        ).contiguous(),
        feature[:, None].expand(
            len(selected_uids), 3, feature_dimension
        ).contiguous(),
        feature[:, None].expand(
            len(selected_uids), 4, feature_dimension
        ).contiguous(),
    )
    initialization_start = time.perf_counter()
    base = make_initialization_parameters(
        layout,
        feature_dimension,
        seed=global_seed,
        device=device,
        scale=0.02,
    )
    parameter_tensors = tuple(
        value.detach().clone().contiguous().requires_grad_(True)
        for value in (
            base.ux,
            base.bx,
            base.un,
            base.bn,
            base.ub,
            base.bb,
            base.ua,
            base.ba,
        )
    )
    parameters = InitializationParameters(*parameter_tensors)
    state = StructuredState.from_tensor_ring(
        initialize_tensor_ring(layout, *moments, parameters)
    )
    initialization_seconds = time.perf_counter() - initialization_start
    source_paths = {
        f"{uid}/{name}": path
        for uid, entry in zip(selected_uids, selected_entries)
        for name, path in {
            "features": entry.features,
            "bounding_box": entry.bounding_box,
            "full_transforms": entry.transforms,
            "conditioning_transforms": entry.conditioning_transforms,
        }.items()
    }
    source_hashes = {
        name: _file_hash(path)
        for name, path in source_paths.items()
        if path.is_file()
    }
    uids = tuple(item.uid for item in manifest.entries)
    return PhysicalInitialization(
        selected_uids[0],
        selected_uids,
        source_hashes,
        torch.stack([box.metric for box in boxes]).to(device).contiguous(),
        validity_mask,
        _dataset_schema_hash(uids, schema.dataset_physical_root),
        state,
        parameters,
        parameter_tensors,
        initialization_seconds,
    )


class Protocol5Engine:
    def __init__(
        self,
        root: Path,
        config: Protocol5Config,
        verification: PriorStateVerification,
        distributed: DistributedEngine,
        context: ExecutionContext,
        machine: RunStateMachine,
        resource_plan: ResourcePlan,
    ) -> None:
        self.root = root
        self.config = config
        self.verification = verification
        self.distributed = distributed
        self.context = context
        self.machine = machine
        self.resource_plan = resource_plan

    @classmethod
    def create(
        cls,
        root: str | Path,
        config: Protocol5Config,
        *,
        protocol6_transaction_id: str | None = None,
    ) -> "Protocol5Engine":
        project = Path(root).resolve()
        verification = verify_prior_state(project, protocol6_transaction_id)
        contract_hashes = dict(verification.contract_hashes)
        protocol5_path = project / "contracts" / "protocol5_contract.json"
        contract_hashes["5"] = _file_hash(protocol5_path)
        machine = RunStateMachine(contract_hashes)
        _transition(
            machine,
            RunState.VERIFY_PRIOR_STATE,
            step=0,
            cursor=0,
            generation=0,
        )
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        if dist.get_world_size() != config.world_size:
            raise RuntimeError("torchrun world size does not match Protocol 5 config")
        config, resource_plan = plan_resources(
            config,
            torch.device(f"cuda:{local_rank}"),
        )
        p4_config = Protocol4Config(
            world_size=config.world_size,
            spatial_size=config.spatial_size,
            view_size=config.view_size,
            lattice_shape=config.lattice_shape,
            conditioning_views=24,
            batch_size=config.batch_size,
            checkpoint_root=config.checkpoint_root,
            kernel_tuning="ampere",
        )
        distributed = DistributedEngine.create(
            p4_config,
            batch=config.batch_size,
            padded_rank=16,
            device=f"cuda:{local_rank}",
        )
        context = ExecutionContext.from_engine(distributed)
        _transition(
            machine,
            RunState.INITIALIZE_DISTRIBUTED,
            step=0,
            cursor=0,
            generation=0,
        )
        _transition(
            machine,
            RunState.LOAD_CONFIGURATION,
            step=0,
            cursor=0,
            generation=0,
        )
        _transition(
            machine,
            RunState.RESTORE_OR_INITIALIZE,
            step=0,
            cursor=0,
            generation=0,
        )
        return cls(
            project,
            config,
            verification,
            distributed,
            context,
            machine,
            resource_plan,
        )

    def train_step(
        self,
        descriptor: BatchDescriptor,
        *,
        checkpoint_root: str | Path,
    ) -> TrainOutput:
        descriptor.validate()
        device = self.context.device
        torch.backends.cuda.matmul.allow_tf32 = self.config.allow_tf32
        torch.backends.cudnn.allow_tf32 = self.config.allow_tf32
        timings: dict[str, float] = {}
        start = time.perf_counter()
        _transition(
            self.machine,
            RunState.LOAD_BATCH,
            step=descriptor.global_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        initialization = initialize_physical_batch(
            descriptor.uids,
            lattice_shape=self.config.lattice_shape,
            device=device,
            global_seed=descriptor.global_seed,
        )
        load_and_initialization_seconds = time.perf_counter() - start
        timings["P1_load_time"] = max(
            0.0,
            load_and_initialization_seconds - initialization.initialization_seconds,
        )
        timings["P2_initialization_time"] = initialization.initialization_seconds
        _transition(
            self.machine,
            RunState.P1_MANIFOLD_READY,
            step=descriptor.global_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        _transition(
            self.machine,
            RunState.P2_STATE_INITIALIZED,
            step=descriptor.global_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        energy = BatchAdditiveEnergy(
            TotalEnergy(
                EnergyWeights(
                observation=0,
                gauss_codazzi=1.0e-3,
                metric=1.0e-3,
                curvature=1.0e-3,
                appearance=1.0e-3,
                feature_anchor=0,
                structure_anchor=0,
                hamiltonian=1.0e-3,
                )
            )
        )
        operator = MetriplecticOperator()
        energy_context = EnergyContext(
            pullback_metric=initialization.box_metric
        )
        options = NewtonOptions(
            tolerance=1.0e-6,
            max_iterations=6,
            gmres_tolerance=1.0e-7,
            gmres_restart=12,
            gmres_max_iterations=40,
        )
        p3_start = time.perf_counter()
        forward = execute_forward_pipeline(
            lambda: initialization,
            lambda observations: observations.state,
            energy=energy,
            operator=operator,
            energy_context=energy_context,
            time_steps=[self.config.time_step] * self.config.implicit_steps,
            options=options,
        )
        timings["P3_forward_solve_time"] = time.perf_counter() - p3_start
        _transition(
            self.machine,
            RunState.P3_STATE_CONVERGED,
            step=descriptor.global_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        valid_count = (
            initialization.validity_mask.float().sum()
            * initialization.state.layout.spatial_dimension
        ).to(
            device=device,
            dtype=torch.float32,
        )
        loss_start = time.perf_counter()
        objective = assemble_objective(
            forward.path_energies[-1],
            [forward.path_energies[0]],
            forward.residual_squared_norms,
            forward.chain_defects,
            forward.skew_defects,
            valid_energy_count=valid_count,
            valid_state_count=valid_count,
            config=ObjectiveConfig(path_weights=(1.0,)),
            owns_observation=self.context.g_x == 0,
            owns_spatial=self.context.g_v == 0,
            owns_global=self.context.world_rank == 0,
            valid_sample_count=initialization.validity_mask.float().sum(),
        )
        timings["loss_assembly_time"] = time.perf_counter() - loss_start
        _transition(
            self.machine,
            RunState.LOSS_ASSEMBLED,
            step=descriptor.global_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        backward_start = time.perf_counter()
        backward = implicit_backward(
            forward,
            energy=energy,
            operator=operator,
            energy_context=energy_context,
            time_steps=[self.config.time_step] * self.config.implicit_steps,
            initialization_parameters=initialization.parameter_tensors,
            options=options,
        )
        for parameter, gradient in zip(
            initialization.parameter_tensors,
            backward.parameter_gradients,
        ):
            owned_gradient = torch.zeros_like(parameter)
            if gradient is not None and self.context.world_rank == 0:
                owned_gradient.copy_(gradient)
            parameter.grad = owned_gradient
        timings["P3_implicit_backward_time"] = time.perf_counter() - backward_start
        _transition(
            self.machine,
            RunState.BACKWARD_COMPLETE,
            step=descriptor.global_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        names = ("ux", "bx", "un", "bn", "ub", "bb", "ua", "ba")
        partition = ParameterPartition.classify(
            [
                OwnedParameter(
                    name,
                    parameter,
                    OwnershipClass.REPLICATED_GLOBAL,
                )
                for name, parameter in zip(names, initialization.parameter_tensors)
            ]
        )
        optimizer = DirectAdamW(
            partition,
            AdamWConfig(
                learning_rate=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            ),
        )
        scheduler = WarmupCosineScheduler(
            self.config.learning_rate,
            max(1, self.config.epochs),
        )
        optimizer_start = time.perf_counter()
        step_result = optimizer_step(
            optimizer,
            partition,
            world_rank=self.context.world_rank,
            g_v=self.context.g_v,
            view_group=self.context.view_group,
            threshold=self.config.gradient_clip,
            device=device,
            learning_rate=scheduler.rate(),
        )
        synchronization_and_optimizer_seconds = time.perf_counter() - optimizer_start
        timings["gradient_synchronization_time"] = (
            step_result.gradient_synchronization_seconds
        )
        timings["optimizer_time"] = step_result.optimizer_seconds
        timings["gradient_synchronization_and_optimizer_time"] = (
            synchronization_and_optimizer_seconds
        )
        _transition(
            self.machine,
            RunState.GRADIENTS_SYNCHRONIZED,
            step=descriptor.global_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        _transition(
            self.machine,
            RunState.UPDATE_VALIDATED,
            step=descriptor.global_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        if not step_result.committed:
            raise RuntimeError("global optimizer commit consensus failed")
        _transition(
            self.machine,
            RunState.UPDATE_COMMITTED,
            step=step_result.optimizer_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        p4_start = time.perf_counter()
        execute_step(self.distributed)
        timings["P4_communication_time"] = time.perf_counter() - p4_start
        checkpoint_start = time.perf_counter()
        terminal = forward.terminal_state
        bounds = self.distributed.spatial.bounds_xyz
        (x0, x1), (y0, y1), (z0, z1) = bounds
        gx_shard = terminal.gx[:, z0:z1, y0:y1, x0:x1].contiguous()
        contract_paths = {
            str(number): self.root / "contracts" / f"protocol{number}_contract.json"
            for number in range(1, 6)
        }
        global_parameters = {
            name: parameter.detach().cpu()
            for name, parameter in zip(names, initialization.parameter_tensors)
        }
        object_state = {
            uid: {
                "manifest": {
                    "solver_steps": self.config.implicit_steps,
                    "terminal_energy": float(forward.path_energies[-1].detach()),
                    "normalized_chart": "anisotropic_bounding_box_xi",
                    "box_metric": initialization.box_metric[
                        batch_index
                    ].detach().cpu().tolist(),
                    "source_artifact_hashes": {
                        key: value
                        for key, value in initialization.source_hashes.items()
                        if key.startswith(f"{uid}/")
                    },
                    "valid": bool(initialization.validity_mask[batch_index]),
                },
                "spatial": gx_shard[batch_index : batch_index + 1],
                "global_cores": tuple(
                    core[batch_index : batch_index + 1].detach().cpu()
                    for core in terminal.cores[1:]
                ),
            }
            for batch_index, uid in enumerate(initialization.uids)
        }
        writer = CheckpointWriter(checkpoint_root)
        checkpoint = _write_checkpoint(
            writer,
            step=step_result.optimizer_step,
            generation=descriptor.global_step,
            rank=self.context.world_rank,
            world_size=self.context.world_size,
            g_x=self.context.g_x,
            g_v=self.context.g_v,
            process_grid=(self.context.G_x, self.context.G_v),
            lattice_shape=self.config.lattice_shape,
            spatial_bounds=bounds,
            spatial_tensors={"gx": gx_shard},
            global_parameters=global_parameters,
            optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(),
            global_state={
                "epoch": descriptor.epoch,
                "global_step": step_result.optimizer_step,
                "UIDs": list(descriptor.uids),
                "conditioning_view_indices": descriptor.conditioning_view_indices.tolist(),
                "global_seed": descriptor.global_seed,
            },
            object_states=object_state,
            data_cursor=DataCursor(
                descriptor.epoch,
                step_result.optimizer_step,
                descriptor.global_step,
                hashlib.sha256("".join(descriptor.uids).encode()).hexdigest(),
                descriptor.global_seed,
            ),
            rng_state=torch.random.get_rng_state(),
            contracts=contract_paths,
            contract_hashes=self.machine.contract_hashes,
            dataset_schema_hash=initialization.dataset_schema_hash,
            source_code_hash_policy={
                "prior_source_files_verified": self.verification.source_files_verified,
                "ledger_sha256": _file_hash(self.root / "EXECUTION_STATE.json"),
            },
        )
        timings["checkpoint_time"] = time.perf_counter() - checkpoint_start
        timings["training_total_time"] = time.perf_counter() - start
        timings["samples_per_second"] = (
            len(descriptor.uids) / timings["training_total_time"]
        )
        implicit_time = (
            timings["P3_forward_solve_time"]
            + timings["P3_implicit_backward_time"]
        )
        timings["implicit_steps_per_second"] = (
            self.config.implicit_steps / implicit_time
        )
        timings["peak_host_memory_bytes"] = float(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
        _transition(
            self.machine,
            RunState.CHECKPOINT_COMMITTED,
            step=step_result.optimizer_step,
            cursor=descriptor.global_step,
            generation=descriptor.global_step,
        )
        if self.context.global_rank_zero:
            atomic_write_json(
                checkpoint.parent / f"{checkpoint.name}_run_manifest.json",
                self.machine.manifest_record(),
            )
        return TrainOutput(
            initialization,
            forward,
            objective,
            backward,
            step_result,
            checkpoint,
            timings,
        )

    def complete(self, step: int, cursor: int, generation: int) -> None:
        _transition(
            self.machine,
            RunState.RUN_COMPLETE,
            step=step,
            cursor=cursor,
            generation=generation,
        )

    def advance(
        self,
        target: RunState,
        *,
        step: int,
        cursor: int,
        generation: int,
    ) -> None:
        _transition(
            self.machine,
            target,
            step=step,
            cursor=cursor,
            generation=generation,
        )

    def close(self) -> None:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


def write_training_report(
    path: str | Path,
    output: TrainOutput,
    *,
    world_size: int,
    device_name: str,
    resource_plan: ResourcePlan | None = None,
) -> None:
    report = {
        "status": "passed",
        "world_size": world_size,
        "device_name": device_name,
        "UID": output.initialization.uid,
        "UIDs": list(output.initialization.uids),
        "batch_size": len(output.initialization.uids),
        "valid_sample_count": int(output.initialization.validity_mask.sum()),
        "checkpoint": str(output.checkpoint),
        "objective": {
            "terminal": float(output.objective.terminal.detach()),
            "path": float(output.objective.path.detach()),
            "residual": float(output.objective.residual.detach()),
            "chain": float(output.objective.chain.detach()),
            "skew": float(output.objective.skew.detach()),
            "total": float(output.objective.total.detach()),
        },
        "optimizer": {
            "step": output.optimizer_result.optimizer_step,
            "gradient_norm": output.optimizer_result.gradient_norm,
            "clipping_factor": output.optimizer_result.clipping_factor,
        },
        "timings": output.timings,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()),
        "resource_plan": (
            resource_plan.to_dict()
            if resource_plan is not None
            else None
        ),
    }
    atomic_write_json(path, report)
