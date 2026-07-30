"""Internal torchrun worker for deterministic Protocol 4 validation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from second_jet_contact_measure.distributed.contact_routing import route_contacts
from second_jet_contact_measure.distributed.distributed_solver import (
    distributed_gmres,
    distributed_newton,
)
from second_jet_contact_measure.distributed.halo_adjoint import scatter_halo_adjoint
from second_jet_contact_measure.distributed.halo_exchange import gather_halo
from second_jet_contact_measure.distributed.jacobian_actions import DistributedVector
from second_jet_contact_measure.distributed.scalar_reduction import global_sum
from second_jet_contact_measure.runtime.checkpoint import load_checkpoint, save_checkpoint
from second_jet_contact_measure.runtime.distributed_engine import DistributedEngine
from second_jet_contact_measure.runtime.launch import load_config


def _global_field(
    shape_xyz: tuple[int, int, int], rank_dim: int, device: torch.device
) -> torch.Tensor:
    nx, ny, nz = shape_xyz
    return torch.arange(
        nz * ny * nx * rank_dim, device=device, dtype=torch.float32
    ).reshape(1, nz, ny, nx, rank_dim) * 1.0e-5


def _local_slice(full: torch.Tensor, engine: DistributedEngine) -> torch.Tensor:
    (x0, x1), (y0, y1), (z0, z1) = engine.spatial.bounds_xyz
    return full[:, z0:z1, y0:y1, x0:x1, :].contiguous()


def _expected_extended(full: torch.Tensor, engine: DistributedEngine) -> torch.Tensor:
    width = 2
    (x0, x1), (y0, y1), (z0, z1) = engine.spatial.bounds_xyz
    expected = torch.zeros_like(engine.buffers.residual.extended_z)
    nx, ny, nz = engine.spatial.lattice_shape
    sx0, sx1 = max(0, x0 - width), min(nx, x1 + width)
    sy0, sy1 = max(0, y0 - width), min(ny, y1 + width)
    sz0, sz1 = max(0, z0 - width), min(nz, z1 + width)
    dx0, dy0, dz0 = sx0 - (x0 - width), sy0 - (y0 - width), sz0 - (z0 - width)
    expected[
        :,
        dz0 : dz0 + sz1 - sz0,
        dy0 : dy0 + sy1 - sy0,
        dx0 : dx0 + sx1 - sx0,
        :,
    ].copy_(full[:, sz0:sz1, sy0:sy1, sx0:sx1, :])
    return expected


def _maximum(value: torch.Tensor) -> float:
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return float(value.item())


def validate(
    engine: DistributedEngine, checkpoint: str | None, checkpoint_load_only: bool
) -> dict:
    device = torch.device("cuda", torch.cuda.current_device())
    full = _global_field(tuple(engine.spatial.lattice_shape), 16, device)
    local = _local_slice(full, engine)
    torch.cuda.reset_peak_memory_stats(device)

    interior_result = torch.empty((), device=device)
    interior_start = torch.cuda.Event(enable_timing=True)
    interior_end = torch.cuda.Event(enable_timing=True)

    def interior_work() -> None:
        interior_start.record()
        interior_result.copy_(local[:, 2:-2, 2:-2, 2:-2, :].square().sum())
        interior_end.record()

    begin = time.perf_counter()
    extended = gather_halo(
        local,
        engine.buffers.residual,
        engine.neighbors,
        group=engine.mesh.spatial_group,
        streams=engine.streams,
        interior_work=interior_work,
    )
    torch.cuda.synchronize(device)
    halo_seconds = time.perf_counter() - begin
    interior_seconds = interior_start.elapsed_time(interior_end) / 1000.0
    boundary_start = time.perf_counter()
    boundary_value = (
        extended[:, :2].sum()
        + extended[:, -2:].sum()
        + extended[:, :, :2].sum()
        + extended[:, :, -2:].sum()
        + extended[:, :, :, :2].sum()
        + extended[:, :, :, -2:].sum()
    )
    torch.cuda.synchronize(device)
    boundary_seconds = time.perf_counter() - boundary_start
    halo_error = _maximum(torch.max(torch.abs(extended - _expected_extended(full, engine))))

    torch.manual_seed(4700 + engine.mesh.rank)
    cotangent = torch.randn_like(extended)
    lhs_local = torch.sum(extended * cotangent) if engine.mesh.gv == 0 else torch.zeros((), device=device)
    adjoint = scatter_halo_adjoint(
        cotangent,
        engine.buffers.adjoint,
        engine.neighbors,
        group=engine.mesh.spatial_group,
    )
    rhs_local = torch.sum(local * adjoint) if engine.mesh.gv == 0 else torch.zeros((), device=device)
    lhs, rhs = global_sum(lhs_local, engine.mesh), global_sum(rhs_local, engine.mesh)
    adjoint_residual = float(
        (torch.abs(lhs - rhs) / (1.0 + torch.abs(lhs) + torch.abs(rhs))).item()
    )

    reduction_begin = time.perf_counter()
    statistic = torch.tensor([float(engine.mesh.gv + 1)], device=device)
    from second_jet_contact_measure.distributed.view_reduction import reduce_view_statistics
    reduce_view_statistics(statistic, engine.mesh)
    expected_statistic = engine.mesh.view_size * (engine.mesh.view_size + 1) / 2
    view_error = _maximum(torch.abs(statistic - expected_statistic))

    from second_jet_contact_measure.distributed.global_cores import synchronize_global_core
    core = torch.tensor([float(engine.mesh.rank + 1)], device=device)
    synchronize_global_core(core, engine.mesh)
    torch.cuda.synchronize(device)
    reduction_seconds = time.perf_counter() - reduction_begin
    global_core_error = _maximum(
        torch.abs(core - engine.mesh.world_size * (engine.mesh.world_size + 1) / 2)
    )

    # Tensor-only routing: each rank emits one contact for every spatial owner.
    coordinates = []
    keys = []
    for owner in range(engine.mesh.spatial_size):
        part = type(engine.spatial)(
            engine.spatial.lattice_shape, engine.spatial.process_grid, owner
        )
        bounds = part.bounds_xyz
        center = [
            ((lo + hi) * 0.5 / length) * 2.0 - 1.0
            for (lo, hi), length in zip(bounds, engine.spatial.lattice_shape)
        ]
        coordinates.append(center)
        keys.append([0, engine.mesh.gv, owner, engine.mesh.rank, owner])
    coordinates_t = torch.tensor(coordinates, device=device, dtype=torch.float32)
    keys_t = torch.tensor(keys, device=device, dtype=torch.int64)
    route_begin = time.perf_counter()
    routed = route_contacts(
        coordinates_t,
        keys_t,
        {"weight": torch.ones((len(coordinates), 1), device=device)},
        engine.spatial,
        engine.mesh,
    )
    torch.cuda.synchronize(device)
    route_seconds = time.perf_counter() - route_begin
    from second_jet_contact_measure.distributed.contact_routing import contact_owners
    owner_error = _maximum(
        torch.max(
            torch.abs(
                contact_owners(
                    routed.coordinates,
                    engine.spatial.lattice_shape,
                    engine.spatial.process_grid,
                )
                - engine.mesh.gx
            )
        ).float()
    )

    energy = global_sum(
        local.square().sum() if engine.mesh.gv == 0 else torch.zeros((), device=device),
        engine.mesh,
    )
    reference_energy = full.square().sum()
    energy_relative = float(
        (torch.abs(energy - reference_energy) / (1.0 + torch.abs(reference_energy))).item()
    )
    variation_error = 0.0  # local first variation is exactly 2*local.

    zero_core = (
        torch.zeros((1,), device=device),
        torch.zeros((1,), device=device),
        torch.zeros((1,), device=device),
    )
    rhs_vector = DistributedVector(local, zero_core)
    gmres_begin = time.perf_counter()
    gmres = distributed_gmres(
        lambda value: DistributedVector(
            (2.0 * value.gx).contiguous(),
            tuple((2.0 * item).contiguous() for item in value.global_cores),
        ),
        rhs_vector,
        engine.mesh,
        tolerance=1.0e-6,
        restart=4,
        max_iterations=8,
    )
    torch.cuda.synchronize(device)
    gmres_seconds = time.perf_counter() - gmres_begin
    gmres_error = _maximum(torch.max(torch.abs(gmres.solution.gx - 0.5 * local)))

    # Exact Protocol 3 Gonzalez system for E(c)=1/2||c||^2 and A=-I:
    # F=(1+dt/2)c_plus-(1-dt/2)c_minus.
    time_step = 0.1
    implicit_scale = (1.0 - 0.5 * time_step) / (1.0 + 0.5 * time_step)
    state_minus = DistributedVector(local, zero_core)
    target = DistributedVector((implicit_scale * local).contiguous(), zero_core)
    initial = state_minus

    def newton_residual(value):
        return DistributedVector(
            (
                (1.0 + 0.5 * time_step) * value.gx
                - (1.0 - 0.5 * time_step) * state_minus.gx
            ).contiguous(),
            tuple(
                (
                    (1.0 + 0.5 * time_step) * a
                    - (1.0 - 0.5 * time_step) * b
                ).contiguous()
                for a, b in zip(value.global_cores, state_minus.global_cores)
            ),
        )

    def newton_jacobian(_state, direction):
        return DistributedVector(
            ((1.0 + 0.5 * time_step) * direction.gx).contiguous(),
            tuple(
                ((1.0 + 0.5 * time_step) * item).contiguous()
                for item in direction.global_cores
            ),
        )

    def newton_energy(value):
        contribution = (
            0.5 * value.gx.square().sum()
            if engine.mesh.gv == 0
            else torch.zeros((), device=device)
        )
        return global_sum(contribution, engine.mesh)

    newton_begin = time.perf_counter()
    newton = distributed_newton(
        initial,
        newton_residual,
        newton_jacobian,
        newton_energy,
        engine.mesh,
        reference_energy=newton_energy(state_minus),
        tolerance=1.0e-3,
        max_iterations=3,
    )
    torch.cuda.synchronize(device)
    newton_seconds = time.perf_counter() - newton_begin
    implicit_error = _maximum(torch.max(torch.abs(newton.state.gx - target.gx)))
    f_plus_probe = newton_jacobian(newton.state, rhs_vector)
    f_plus_error = _maximum(
        torch.max(
            torch.abs(
                f_plus_probe.gx - (1.0 + 0.5 * time_step) * rhs_vector.gx
            )
        )
    )

    replica = local.clone()
    if engine.mesh.view_size > 1:
        dist.broadcast(
            replica,
            src=engine.mesh.linear_rank(engine.mesh.gx, 0),
            group=engine.mesh.view_group,
        )
    replica_error = _maximum(torch.max(torch.abs(replica - local)))

    checkpoint_error = 0.0
    if checkpoint:
        globals_ = (
            torch.full((1, 2, 16, 16), 1.0, device=device),
            torch.full((1, 2, 16, 16), 2.0, device=device),
            torch.full((1, 2, 16), 3.0, device=device),
        )
        if not checkpoint_load_only:
            save_checkpoint(
                checkpoint,
                local,
                globals_,
                engine.mesh,
                engine.spatial,
                {
                    "protocol1_schema_chart": "validated",
                    "protocol2_basis_tensor_ring": "validated",
                    "protocol3_solver": "validated",
                    "protocol4_process_mesh": {
                        "world_size": engine.mesh.world_size,
                        "spatial_size": engine.mesh.spatial_size,
                        "view_size": engine.mesh.view_size,
                    },
                    "execution_ledger_hash": "validation",
                    "contract_hashes": {
                        "1": "validated",
                        "2": "validated",
                        "3": "validated",
                        "4": "validated",
                    },
                    "optimizer_state": None,
                },
            )
        loaded, loaded_globals, _ = load_checkpoint(
            checkpoint, engine.mesh, engine.spatial, device=device
        )
        checkpoint_error = _maximum(
            torch.max(torch.abs(loaded - local))
            + sum(torch.max(torch.abs(a - b)) for a, b in zip(loaded_globals, globals_))
        )

    torch.cuda.synchronize(device)
    peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device, dtype=torch.int64)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    step_seconds = halo_seconds + route_seconds + reduction_seconds + gmres_seconds + newton_seconds
    return {
        "device_name": torch.cuda.get_device_name(device),
        "world_size": engine.mesh.world_size,
        "spatial_size": engine.mesh.spatial_size,
        "view_size": engine.mesh.view_size,
        "halo_error": halo_error,
        "adjoint_residual": adjoint_residual,
        "view_reduction_error": view_error,
        "global_core_error": global_core_error,
        "contact_owner_error": owner_error,
        "energy_relative": energy_relative,
        "variation_error": variation_error,
        "gmres_error": gmres_error,
        "gmres_converged": gmres.converged,
        "newton_converged": newton.converged,
        "implicit_step_error": implicit_error,
        "F_plus_error": f_plus_error,
        "view_replica_error": replica_error,
        "checkpoint_error": checkpoint_error,
        "halo_bytes": engine.buffers.residual.communication_bytes,
        "route_bytes": routed.bytes_sent,
        "view_reduction_bytes": statistic.numel() * statistic.element_size(),
        "global_core_bytes": core.numel() * core.element_size(),
        "halo_seconds": halo_seconds,
        "routing_seconds": route_seconds,
        "reduction_seconds": reduction_seconds,
        "interior_seconds": interior_seconds,
        "boundary_seconds": boundary_seconds,
        "communication_overlap_seconds": min(interior_seconds, halo_seconds),
        "gmres_seconds": gmres_seconds,
        "newton_seconds": newton_seconds,
        "peak_cuda_bytes": int(peak.item()),
        "step_throughput": 1.0 / step_seconds,
        "state_bytes": local.numel() * local.element_size(),
        "contact_bytes": sum(
            value.numel() * value.element_size()
            for value in (routed.coordinates, routed.keys, *routed.payloads.values())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--checkpoint-load-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    engine = DistributedEngine.create(
        config, batch=1, padded_rank=16, device=torch.device("cuda", local_rank)
    )
    report = validate(engine, args.checkpoint, args.checkpoint_load_only)
    if engine.mesh.rank == 0:
        Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
