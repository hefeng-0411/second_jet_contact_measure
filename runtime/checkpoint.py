"""Process-grid-independent canonical checkpoint save/load."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from ..distributed.process_mesh import ProcessMesh
from ..distributed.spatial_partition import SpatialPartition


CHECKPOINT_VERSION = 1
REQUIRED_METADATA = {
    "protocol1_schema_chart",
    "protocol2_basis_tensor_ring",
    "protocol3_solver",
    "protocol4_process_mesh",
    "execution_ledger_hash",
    "contract_hashes",
}


def ledger_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_checkpoint_metadata(metadata: dict) -> None:
    missing = REQUIRED_METADATA - set(metadata)
    if missing:
        raise ValueError(f"checkpoint metadata missing required fields: {sorted(missing)}")
    hashes = metadata["contract_hashes"]
    if not isinstance(hashes, dict) or set(hashes) != {"1", "2", "3", "4"}:
        raise ValueError("checkpoint contract_hashes must contain Protocols 1-4")


def _canonical_spatial(
    local_gx: torch.Tensor,
    mesh: ProcessMesh,
    partition: SpatialPartition,
) -> torch.Tensor | None:
    batch, _, _, _, rank_dim = local_gx.shape
    nx, ny, nz = partition.lattice_shape
    full = (
        torch.empty((batch, nz, ny, nx, rank_dim), device=local_gx.device, dtype=local_gx.dtype)
        if mesh.rank == 0
        else None
    )
    if not dist.is_initialized() or mesh.world_size == 1:
        assert full is not None
        full.copy_(local_gx)
        return full
    # Only gv=0 owns a canonical spatial shard; tensors are transferred directly.
    if mesh.gv == 0:
        if mesh.rank == 0:
            assert full is not None
            for gx in range(mesh.spatial_size):
                part = SpatialPartition(partition.lattice_shape, partition.process_grid, gx)
                (x0, x1), (y0, y1), (z0, z1) = part.bounds_xyz
                if gx == 0:
                    shard = local_gx
                else:
                    shape = (batch, z1 - z0, y1 - y0, x1 - x0, rank_dim)
                    shard = torch.empty(shape, device=local_gx.device, dtype=local_gx.dtype)
                    dist.recv(shard, src=mesh.linear_rank(gx, 0))
                full[:, z0:z1, y0:y1, x0:x1, :].copy_(shard)
        else:
            dist.send(local_gx.contiguous(), dst=0)
    dist.barrier()
    return full


def save_checkpoint(
    path: str | Path,
    local_gx: torch.Tensor,
    global_cores: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    mesh: ProcessMesh,
    partition: SpatialPartition,
    metadata: dict,
) -> None:
    validate_checkpoint_metadata(metadata)
    canonical = _canonical_spatial(local_gx, mesh, partition)
    if mesh.rank == 0:
        payload = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "metadata": metadata,
            "lattice_shape": partition.lattice_shape,
            "gx": canonical.cpu(),
            "global_cores": tuple(core.cpu() for core in global_cores),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
    if dist.is_initialized():
        dist.barrier()


def load_checkpoint(
    path: str | Path,
    mesh: ProcessMesh,
    partition: SpatialPartition,
    *,
    device: torch.device | str,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict]:
    payload = torch.load(path, map_location=device, weights_only=False) if mesh.rank == 0 else None
    (x0, x1), (y0, y1), (z0, z1) = partition.bounds_xyz
    if mesh.rank == 0:
        assert payload is not None and payload["checkpoint_version"] == CHECKPOINT_VERSION
        full = payload["gx"]
        globals_ = tuple(payload["global_cores"])
    else:
        full = None
        globals_ = ()
    full_shape = _broadcast_gx_shape(payload, mesh, device)
    local_shape = (
        full_shape[0],
        z1 - z0,
        y1 - y0,
        x1 - x0,
        full_shape[-1],
    )
    local = torch.empty(local_shape, device=device, dtype=torch.float32)
    if dist.is_initialized() and mesh.world_size > 1:
        if mesh.gv == 0:
            if mesh.rank == 0:
                assert full is not None
                for gx in range(mesh.spatial_size):
                    part = SpatialPartition(partition.lattice_shape, partition.process_grid, gx)
                    xb, yb, zb = part.bounds_xyz
                    shard = full[:, zb[0]:zb[1], yb[0]:yb[1], xb[0]:xb[1], :].contiguous()
                    if gx == 0:
                        local.copy_(shard)
                    else:
                        dist.send(shard, dst=mesh.linear_rank(gx, 0))
            else:
                dist.recv(local, src=0)
        dist.broadcast(local, src=mesh.linear_rank(mesh.gx, 0), group=mesh.view_group)
        core_shapes = _broadcast_core_shapes(globals_, mesh, device)
        received = []
        for index, shape in enumerate(core_shapes):
            tensor = globals_[index] if mesh.rank == 0 else torch.empty(shape, device=device)
            dist.broadcast(tensor, src=0)
            received.append(tensor)
        globals_out = tuple(received)
        metadata = payload["metadata"] if mesh.rank == 0 else {}
    else:
        assert payload is not None
        local.copy_(payload["gx"][:, z0:z1, y0:y1, x0:x1, :])
        globals_out = tuple(core.to(device) for core in payload["global_cores"])
        metadata = payload["metadata"]
    return local.contiguous(), globals_out, metadata


def _broadcast_gx_shape(payload, mesh, device) -> tuple[int, ...]:
    value = torch.tensor(
        tuple(payload["gx"].shape) if mesh.rank == 0 else (0, 0, 0, 0, 0),
        device=device,
        dtype=torch.int64,
    )
    if dist.is_initialized():
        dist.broadcast(value, src=0)
    return tuple(value.tolist())


def _broadcast_core_shapes(globals_, mesh, device):
    if mesh.rank == 0:
        flat = [len(globals_)]
        for core in globals_:
            flat.extend([core.ndim, *core.shape])
        header = torch.tensor(flat, device=device, dtype=torch.int64)
        length = torch.tensor(header.numel(), device=device, dtype=torch.int64)
    else:
        length = torch.zeros((), device=device, dtype=torch.int64)
    dist.broadcast(length, src=0)
    if mesh.rank != 0:
        header = torch.empty(int(length.item()), device=device, dtype=torch.int64)
    dist.broadcast(header, src=0)
    values = header.tolist()
    count, cursor, shapes = values[0], 1, []
    for _ in range(count):
        ndim = values[cursor]; cursor += 1
        shapes.append(tuple(values[cursor:cursor + ndim])); cursor += ndim
    return shapes
