"""Stable tensor-only contact routing to spatial owners."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from ..profiling.nvtx import profile_range
from .process_mesh import ProcessMesh
from .spatial_partition import SpatialPartition


@dataclass(frozen=True)
class RoutedContacts:
    coordinates: torch.Tensor
    keys: torch.Tensor
    payloads: dict[str, torch.Tensor]
    send_counts: torch.Tensor
    receive_counts: torch.Tensor
    bytes_sent: int


def contact_owners(
    coordinates: torch.Tensor,
    lattice_shape: tuple[int, int, int],
    process_grid: tuple[int, int, int],
) -> torch.Tensor:
    """Map xi-space coordinates in [-1,1] to deterministic spatial ranks."""
    normalized = ((coordinates + 1.0) * 0.5).clamp(0.0, 1.0 - torch.finfo(coordinates.dtype).eps)
    shape = torch.tensor(lattice_shape, device=coordinates.device, dtype=coordinates.dtype)
    indices = torch.floor(normalized * shape).to(torch.int64)
    grid = torch.tensor(process_grid, device=coordinates.device, dtype=torch.int64)
    coords = torch.minimum(
        grid - 1,
        torch.div((indices + 1) * grid - 1, torch.tensor(lattice_shape, device=coordinates.device), rounding_mode="floor"),
    )
    return coords[:, 0] + grid[0] * (coords[:, 1] + grid[1] * coords[:, 2])


def _stable_order(owners: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    if keys.ndim != 2:
        raise ValueError("contact keys must have shape [N,K]")
    order = torch.arange(keys.shape[0], device=keys.device)
    for column in range(keys.shape[1] - 1, -1, -1):
        order = order[torch.argsort(keys[order, column], stable=True)]
    order = order[torch.argsort(owners[order], stable=True)]
    return order


@profile_range("P4 contact routing")
def route_contacts(
    coordinates: torch.Tensor,
    keys: torch.Tensor,
    payloads: dict[str, torch.Tensor],
    partition: SpatialPartition,
    mesh: ProcessMesh,
) -> RoutedContacts:
    if not coordinates.is_cuda or coordinates.shape[-1] != 3:
        raise ValueError("contact coordinates must be CUDA [N,3]")
    if keys.shape[0] != coordinates.shape[0]:
        raise ValueError("contact keys and coordinates differ in length")
    if any(value.shape[0] != coordinates.shape[0] for value in payloads.values()):
        raise ValueError("all SoA payloads must share the contact dimension")
    owners = contact_owners(coordinates, partition.lattice_shape, partition.process_grid)
    order = _stable_order(owners, keys)
    owners = owners[order]
    send_counts = torch.bincount(owners, minlength=mesh.spatial_size).to(torch.int64)
    receive_counts = torch.empty_like(send_counts)
    if dist.is_initialized() and mesh.spatial_size > 1:
        dist.all_to_all_single(receive_counts, send_counts, group=mesh.spatial_group)
    else:
        receive_counts.copy_(send_counts)
    input_splits = send_counts.tolist()
    output_splits = receive_counts.tolist()

    def exchange(tensor: torch.Tensor) -> torch.Tensor:
        source = tensor[order].contiguous()
        shape = (int(receive_counts.sum().item()),) + tensor.shape[1:]
        output = torch.empty(shape, device=tensor.device, dtype=tensor.dtype).contiguous()
        if dist.is_initialized() and mesh.spatial_size > 1:
            dist.all_to_all_single(
                output,
                source,
                output_split_sizes=output_splits,
                input_split_sizes=input_splits,
                group=mesh.spatial_group,
            )
        else:
            output.copy_(source)
        return output

    routed_coordinates = exchange(coordinates)
    routed_keys = exchange(keys)
    routed_payloads = {name: exchange(value) for name, value in payloads.items()}
    bytes_sent = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (coordinates, keys, *payloads.values())
    )
    return RoutedContacts(
        routed_coordinates,
        routed_keys,
        routed_payloads,
        send_counts,
        receive_counts,
        bytes_sent,
    )
