"""Deterministic fixed-decomposition marching tetrahedra."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MeshProjection:
    vertices: torch.Tensor
    faces: torch.Tensor
    normals: torch.Tensor
    colors: torch.Tensor


_CORNERS = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)
_TETRAHEDRA = (
    (0, 5, 1, 6),
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
)
_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_TRIANGLES = {
    0: (),
    1: ((0, 3, 2),),
    2: ((0, 1, 4),),
    3: ((2, 3, 1), (1, 3, 4)),
    4: ((1, 2, 5),),
    5: ((0, 3, 1), (1, 3, 5)),
    6: ((0, 4, 2), (2, 4, 5)),
    7: ((3, 4, 5),),
    8: ((3, 5, 4),),
    9: ((0, 2, 4), (2, 5, 4)),
    10: ((0, 1, 3), (1, 5, 3)),
    11: ((1, 5, 2),),
    12: ((2, 1, 3), (1, 4, 3)),
    13: ((0, 4, 1),),
    14: ((0, 2, 3),),
    15: (),
}


def marching_tetrahedra(
    mass: torch.Tensor,
    coordinates: torch.Tensor,
    normals: torch.Tensor,
    colors: torch.Tensor,
    metric: torch.Tensor,
    *,
    isovalue: float,
    minimum_area: float,
) -> MeshProjection:
    if mass.ndim != 3:
        raise ValueError("mesh scalar field must have shape [Z,Y,X]")
    if coordinates.shape != mass.shape + (3,):
        raise ValueError("mesh coordinates must have shape [Z,Y,X,3]")
    if normals.shape != coordinates.shape or colors.shape != coordinates.shape:
        raise ValueError("mesh normal and color lattices differ from coordinates")
    nz, ny, nx = mass.shape
    vertex_map: dict[tuple[int, int], int] = {}
    vertices: list[torch.Tensor] = []
    vertex_normals: list[torch.Tensor] = []
    vertex_colors: list[torch.Tensor] = []
    faces: list[tuple[int, int, int]] = []

    def node_id(z: int, y: int, x: int) -> int:
        return (z * ny + y) * nx + x

    def edge_vertex(
        left: tuple[int, int, int],
        right: tuple[int, int, int],
    ) -> int:
        left_id = node_id(*left)
        right_id = node_id(*right)
        key = (min(left_id, right_id), max(left_id, right_id))
        if key in vertex_map:
            return vertex_map[key]
        left_value = mass[left]
        right_value = mass[right]
        denominator = right_value - left_value
        factor = (isovalue - left_value) / denominator
        position = (1 - factor) * coordinates[left] + factor * coordinates[right]
        normal = (1 - factor) * normals[left] + factor * normals[right]
        metric_normal = metric @ normal
        normal = normal / torch.sqrt(
            torch.clamp(normal @ metric_normal, min=1.0e-12)
        )
        color = ((1 - factor) * colors[left] + factor * colors[right]).clamp(0, 1)
        index = len(vertices)
        vertex_map[key] = index
        vertices.append(position)
        vertex_normals.append(normal)
        vertex_colors.append(color)
        return index

    for z in range(nz - 1):
        for y in range(ny - 1):
            for x in range(nx - 1):
                cube = [
                    (z + dz, y + dy, x + dx)
                    for dx, dy, dz in _CORNERS
                ]
                for tetrahedron in _TETRAHEDRA:
                    nodes = [cube[index] for index in tetrahedron]
                    case = sum(
                        (1 << index) if mass[node] >= isovalue else 0
                        for index, node in enumerate(nodes)
                    )
                    for triangle_edges in _TRIANGLES[case]:
                        triangle = []
                        for edge_index in triangle_edges:
                            local_left, local_right = _EDGES[edge_index]
                            triangle.append(
                                edge_vertex(nodes[local_left], nodes[local_right])
                            )
                        if len(set(triangle)) == 3:
                            faces.append(tuple(triangle))
    if vertices:
        vertex_tensor = torch.stack(vertices).float()
        normal_tensor = torch.stack(vertex_normals).float()
        color_tensor = (
            torch.round(torch.stack(vertex_colors).clamp(0, 1) * 255)
            .to(torch.uint8)
        )
        face_tensor = torch.tensor(
            sorted(faces),
            dtype=torch.int32,
            device=mass.device,
        )
        points = vertex_tensor[face_tensor.long()]
        area = 0.5 * torch.linalg.vector_norm(
            torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]),
            dim=1,
        )
        face_tensor = face_tensor[area >= minimum_area]
    else:
        vertex_tensor = torch.empty((0, 3), device=mass.device)
        normal_tensor = torch.empty((0, 3), device=mass.device)
        color_tensor = torch.empty((0, 3), device=mass.device, dtype=torch.uint8)
        face_tensor = torch.empty((0, 3), device=mass.device, dtype=torch.int32)
    if face_tensor.numel() and int(face_tensor.max()) >= vertex_tensor.shape[0]:
        raise RuntimeError("mesh face index exceeds vertex count")
    if not bool(torch.isfinite(vertex_tensor).all() and torch.isfinite(normal_tensor).all()):
        raise FloatingPointError("mesh contains nonfinite geometry")
    return MeshProjection(
        vertex_tensor.contiguous(),
        face_tensor.contiguous(),
        normal_tensor.contiguous(),
        color_tensor.contiguous(),
    )
