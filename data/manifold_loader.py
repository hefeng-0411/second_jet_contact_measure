"""End-to-end Protocol 1 lifting over independent full and conditioning manifolds."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as functional

from ..bridges.vggt_geometry import VGGTGeometryBridge
from ..config.paths import PathConfig
from ..config.runtime import RuntimeConfig
from ..config.validation import TensorContract, describe_tensor
from ..errors import ArtifactSchemaError, TensorLayoutError
from ..geometry.camera import NormalizedCameras, normalize_cameras
from ..geometry.contact_quadrature import (
    build_contact_quadrature,
    sparse_anchor_weights,
)
from ..geometry.coordinate_chart import CoordinateChart, compose_coordinate_chart
from ..geometry.image_jets import pack_second_image_jets
from ..geometry.rays import RayBundle, metric_normalized_rays
from .artifact_schema import ArtifactSchema, discover_artifact_schema
from .bounding_box import BoundingBox, parse_bounding_box_tolerant
from .image_bank import (
    ImageBank,
    decode_conditioning_image_bank,
    decode_full_image_bank,
)
from .pinned_batch import asynchronous_to, empty_pinned
from .ply_support import load_optional_voxels
from .sparse_archives import CanonicalArchive, load_feature_archives, load_ss_archives
from .transforms import TransformBank, parse_transform_bank_tolerant
from .uid_manifest import UIDArtifacts, UIDManifest, build_uid_manifest


_FULL_HEIGHT = 512
_FULL_WIDTH = 512
_CONDITIONING_SOURCE_HEIGHT = 1024
_CONDITIONING_SOURCE_WIDTH = 1024
_CONDITIONING_HEIGHT = 518
_CONDITIONING_WIDTH = 518


@dataclass(frozen=True)
class Protocol1Batch:
    """Immutable public Protocol 1 tensor record with explicit validity."""

    uids: tuple[str, ...]
    full_ray_offsets: torch.Tensor
    conditioning_ray_offsets: torch.Tensor
    artifact_schema: ArtifactSchema
    dataset_physical_root: Path
    full_view_indices: torch.Tensor
    conditioning_view_indices: torch.Tensor
    full_image_validity_mask: torch.Tensor
    conditioning_image_validity_mask: torch.Tensor
    full_camera_validity_mask: torch.Tensor
    conditioning_camera_validity_mask: torch.Tensor
    full_geometry_validity_mask: torch.Tensor
    conditioning_geometry_validity_mask: torch.Tensor
    box_validity_mask: torch.Tensor
    artifact_affine_validity_mask: torch.Tensor
    feature_validity_mask: torch.Tensor
    ss_validity_mask: torch.Tensor
    voxel_validity_mask: torch.Tensor
    contact_validity_mask: torch.Tensor
    full_images_host_pinned: torch.Tensor
    conditioning_images_host_pinned: torch.Tensor
    conditioning_images_cuda: torch.Tensor
    full_extrinsics_raw: torch.Tensor
    full_extrinsics_normalized: torch.Tensor
    full_intrinsics: torch.Tensor
    conditioning_extrinsics_raw: torch.Tensor
    conditioning_extrinsics_normalized: torch.Tensor
    conditioning_source_intrinsics: torch.Tensor
    conditioning_intrinsics: torch.Tensor
    artifact_affine: torch.Tensor
    raw_to_normalized_affine: torch.Tensor
    box_min: torch.Tensor
    box_max: torch.Tensor
    box_center: torch.Tensor
    box_half_extent: torch.Tensor
    box_metric: torch.Tensor
    box_metric_inverse: torch.Tensor
    box_volume_jacobian: torch.Tensor
    full_camera_centers_normalized: torch.Tensor
    conditioning_camera_centers_normalized: torch.Tensor
    full_ray_directions_x: torch.Tensor
    full_ray_directions_y: torch.Tensor
    full_ray_directions_z: torch.Tensor
    conditioning_ray_directions_x: torch.Tensor
    conditioning_ray_directions_y: torch.Tensor
    conditioning_ray_directions_z: torch.Tensor
    image_jets_packed: torch.Tensor
    vggt_depth_metric: torch.Tensor
    vggt_confidence: torch.Tensor
    vggt_points_normalized: torch.Tensor
    ray_consistency: torch.Tensor
    full_packed_to_bvhw: torch.Tensor
    conditioning_packed_to_bvhw: torch.Tensor
    ray_contact_depths: torch.Tensor
    ray_contact_positions_x: torch.Tensor
    ray_contact_positions_y: torch.Tensor
    ray_contact_positions_z: torch.Tensor
    ray_contact_weights: torch.Tensor
    features_coordinates: torch.Tensor
    features_positions_normalized: torch.Tensor
    features_values: torch.Tensor
    features_offsets: torch.Tensor
    ss_coordinates: torch.Tensor
    ss_positions_normalized: torch.Tensor
    ss_values: torch.Tensor
    ss_offsets: torch.Tensor
    voxel_points_optional: torch.Tensor | None
    voxel_offsets_optional: torch.Tensor | None
    tensor_contracts: tuple[TensorContract, ...]


def _pin_archive(archive: CanonicalArchive) -> CanonicalArchive:
    pinned_tensors: list[torch.Tensor] = []
    for source in (
        archive.coordinates,
        archive.positions_normalized,
        archive.values,
        archive.offsets,
    ):
        target = empty_pinned(source.shape, source.dtype)
        target.copy_(source)
        pinned_tensors.append(target)
    return CanonicalArchive(
        pinned_tensors[0],
        pinned_tensors[1],
        pinned_tensors[2],
        pinned_tensors[3],
        archive.logical_channels,
        archive.lattice_shape,
        archive.validity_mask,
    )


def _fixed_offsets(
    batch_size: int, views: int, height: int, width: int
) -> torch.Tensor:
    rows_per_uid = views * height * width
    return (
        torch.arange(batch_size + 1, dtype=torch.int64) * rows_per_uid
    ).contiguous()


def _ray_index_map(
    batch: int, views: int, height: int, width: int
) -> torch.Tensor:
    view_grid, row_grid, column_grid = torch.meshgrid(
        torch.arange(views, dtype=torch.int32),
        torch.arange(height, dtype=torch.int32),
        torch.arange(width, dtype=torch.int32),
        indexing="ij",
    )
    batch_column = torch.full_like(view_grid, batch)
    return torch.stack(
        (
            batch_column.reshape(-1),
            view_grid.reshape(-1),
            row_grid.reshape(-1),
            column_grid.reshape(-1),
        ),
        dim=1,
    ).contiguous()


def _choose_shared_affine(
    full: TransformBank, conditioning: TransformBank
) -> tuple[torch.Tensor, bool]:
    """Choose one raw-object chart without coupling either camera manifold."""
    if full.artifact_affine_valid and conditioning.artifact_affine_valid:
        consistent = torch.allclose(
            full.artifact_affine,
            conditioning.artifact_affine,
            atol=1.0e-6,
            rtol=1.0e-6,
        )
        return full.artifact_affine, bool(consistent)
    if full.artifact_affine_valid:
        return full.artifact_affine, True
    if conditioning.artifact_affine_valid:
        return conditioning.artifact_affine, True
    return torch.eye(4, dtype=torch.float32), False


def _copy_image_banks(
    banks: Sequence[ImageBank],
    views: int,
    height: int,
    width: int,
) -> torch.Tensor:
    destination = empty_pinned(
        (len(banks) * views, 4, height, width),
        torch.uint8,
        channels_last=True,
    )
    for batch, bank in enumerate(banks):
        if bank.tensor.shape != (views, 4, height, width):
            raise TensorLayoutError(
                f"tensor=image bank; observed shape={tuple(bank.tensor.shape)}; "
                f"required invariant={(views, 4, height, width)}"
            )
        destination[batch * views : (batch + 1) * views].copy_(bank.tensor)
    return destination


def _slabbed_rays(
    camera: NormalizedCameras,
    chart: CoordinateChart,
    validity: torch.Tensor,
    height: int,
    width: int,
    slab_size: int,
    epsilon: float,
    device: torch.device,
) -> torch.Tensor:
    """Generate one fixed manifold in bounded view slabs and mask invalid slots."""
    rows: list[torch.Tensor] = []
    view_count = camera.intrinsics.shape[0]
    for start in range(0, view_count, slab_size):
        end = min(view_count, start + slab_size)
        rays = metric_normalized_rays(
            camera.intrinsics[start:end].to(device),
            camera.camera_to_world_artifact_cv[start:end].to(device),
            chart.artifact_to_normalized.to(device),
            chart.metric.to(device),
            height,
            width,
            epsilon,
        )
        mask = validity[start:end].to(device)[:, None, None, None]
        rows.append((rays.directions * mask).reshape(-1, 3).contiguous())
    return torch.cat(rows, dim=0).contiguous()


def _logical_shapes(record: Protocol1Batch) -> dict[str, tuple[int, ...]]:
    batch_size = len(record.uids)
    full_views = record.full_view_indices.shape[1]
    conditioning_views = record.conditioning_view_indices.shape[1]
    quadrature_order = record.ray_contact_depths.shape[1]
    return {
        "full_images_host_pinned": (
            batch_size,
            full_views,
            4,
            _FULL_HEIGHT,
            _FULL_WIDTH,
        ),
        "conditioning_images_host_pinned": (
            batch_size,
            conditioning_views,
            4,
            _CONDITIONING_SOURCE_HEIGHT,
            _CONDITIONING_SOURCE_WIDTH,
        ),
        "conditioning_images_cuda": (
            batch_size,
            conditioning_views,
            4,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
        ),
        "full_ray_directions_x": (
            batch_size,
            full_views,
            _FULL_HEIGHT,
            _FULL_WIDTH,
        ),
        "full_ray_directions_y": (
            batch_size,
            full_views,
            _FULL_HEIGHT,
            _FULL_WIDTH,
        ),
        "full_ray_directions_z": (
            batch_size,
            full_views,
            _FULL_HEIGHT,
            _FULL_WIDTH,
        ),
        "conditioning_ray_directions_x": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
        ),
        "conditioning_ray_directions_y": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
        ),
        "conditioning_ray_directions_z": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
        ),
        "image_jets_packed": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
            32,
        ),
        "vggt_depth_metric": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
        ),
        "vggt_confidence": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
        ),
        "vggt_points_normalized": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
            3,
        ),
        "ray_consistency": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
        ),
        "full_packed_to_bvhw": (
            batch_size,
            full_views,
            _FULL_HEIGHT,
            _FULL_WIDTH,
            4,
        ),
        "conditioning_packed_to_bvhw": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
            4,
        ),
        "contact_validity_mask": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
        ),
        "ray_contact_depths": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
            quadrature_order,
        ),
        "ray_contact_positions_x": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
            quadrature_order,
        ),
        "ray_contact_positions_y": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
            quadrature_order,
        ),
        "ray_contact_positions_z": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
            quadrature_order,
        ),
        "ray_contact_weights": (
            batch_size,
            conditioning_views,
            _CONDITIONING_HEIGHT,
            _CONDITIONING_WIDTH,
            quadrature_order,
        ),
    }


def _tensor_contracts(record: Protocol1Batch) -> tuple[TensorContract, ...]:
    coordinate_charts = {
        "full_view_indices": "independent full-manifold index [0,149]",
        "conditioning_view_indices": "independent conditioning-manifold index [0,23]",
        "full_images_host_pinned": "independent full-manifold RGBA pixels",
        "conditioning_images_host_pinned": "independent conditioning-manifold RGBA pixels",
        "conditioning_images_cuda": "conditioning RGBA pixels at 518x518",
        "full_extrinsics_raw": "artifact-world OpenCV camera-to-world",
        "conditioning_extrinsics_raw": "artifact-world OpenCV camera-to-world",
        "full_extrinsics_normalized": "OpenCV camera-to-anisotropic-box xi",
        "conditioning_extrinsics_normalized": "OpenCV camera-to-anisotropic-box xi",
        "full_intrinsics": "full-manifold pixel coordinates",
        "conditioning_source_intrinsics": (
            "conditioning-manifold source pixel coordinates at 1024x1024"
        ),
        "conditioning_intrinsics": (
            "conditioning-manifold ray pixel coordinates at 518x518"
        ),
        "artifact_affine": "raw-object to artifact-world affine",
        "raw_to_normalized_affine": "raw-object to anisotropic-box xi affine",
        "box_min": "artifact-world point",
        "box_max": "artifact-world point",
        "box_center": "artifact-world point",
        "box_half_extent": "artifact-world axis extent",
        "box_metric": "shared physical pullback metric on anisotropic-box xi",
        "box_metric_inverse": "inverse shared pullback metric on anisotropic-box xi",
        "box_volume_jacobian": "artifact-world volume per xi volume",
        "full_camera_centers_normalized": "anisotropic bounding-box xi",
        "conditioning_camera_centers_normalized": "anisotropic bounding-box xi",
        "full_ray_directions_x": "xi displacement per artifact-world metric length",
        "full_ray_directions_y": "xi displacement per artifact-world metric length",
        "full_ray_directions_z": "xi displacement per artifact-world metric length",
        "conditioning_ray_directions_x": "xi displacement per artifact-world metric length",
        "conditioning_ray_directions_y": "xi displacement per artifact-world metric length",
        "conditioning_ray_directions_z": "xi displacement per artifact-world metric length",
        "image_jets_packed": "conditioning pixel/ray row",
        "vggt_depth_metric": "artifact-world metric length along conditioning ray",
        "vggt_confidence": "conditioning pixel/ray row",
        "vggt_points_normalized": "anisotropic bounding-box xi",
        "ray_consistency": "artifact-world metric length",
        "full_packed_to_bvhw": "[batch,independent-full-view,row,column]",
        "conditioning_packed_to_bvhw": (
            "[batch,independent-conditioning-view,row,column]"
        ),
        "ray_contact_depths": "artifact-world metric length along conditioning ray",
        "ray_contact_positions_x": "anisotropic bounding-box xi",
        "ray_contact_positions_y": "anisotropic bounding-box xi",
        "ray_contact_positions_z": "anisotropic bounding-box xi",
        "ray_contact_weights": "conditioning-ray quadrature",
        "features_coordinates": "[batch,lattice-z,lattice-y,lattice-x]",
        "features_positions_normalized": "anisotropic bounding-box xi",
        "features_values": "feature lattice row",
        "features_offsets": "feature lattice row",
        "ss_coordinates": "[batch,lattice-z,lattice-y,lattice-x]",
        "ss_positions_normalized": "anisotropic bounding-box xi",
        "ss_values": "structured-latent lattice row",
        "ss_offsets": "structured-latent lattice row",
        "voxel_points_optional": "anisotropic bounding-box xi",
        "voxel_offsets_optional": "optional voxel row",
    }
    validity_masks = {
        "full_images_host_pinned": "full_image_validity_mask",
        "conditioning_images_host_pinned": "conditioning_image_validity_mask",
        "conditioning_images_cuda": "conditioning_image_validity_mask",
        "full_extrinsics_raw": "full_camera_validity_mask",
        "full_extrinsics_normalized": (
            "full_camera_validity_mask & box_validity_mask[:,None]"
        ),
        "full_intrinsics": "full_camera_validity_mask",
        "conditioning_extrinsics_raw": "conditioning_camera_validity_mask",
        "conditioning_extrinsics_normalized": (
            "conditioning_camera_validity_mask & box_validity_mask[:,None]"
        ),
        "conditioning_source_intrinsics": "conditioning_camera_validity_mask",
        "conditioning_intrinsics": "conditioning_camera_validity_mask",
        "artifact_affine": "artifact_affine_validity_mask",
        "raw_to_normalized_affine": (
            "artifact_affine_validity_mask & box_validity_mask"
        ),
        "box_min": "box_validity_mask",
        "box_max": "box_validity_mask",
        "box_center": "box_validity_mask",
        "box_half_extent": "box_validity_mask",
        "box_metric": "box_validity_mask",
        "box_metric_inverse": "box_validity_mask",
        "box_volume_jacobian": "box_validity_mask",
        "full_camera_centers_normalized": (
            "full_camera_validity_mask & box_validity_mask[:,None]"
        ),
        "conditioning_camera_centers_normalized": (
            "conditioning_camera_validity_mask & box_validity_mask[:,None]"
        ),
        "full_ray_directions_x": "full_geometry_validity_mask",
        "full_ray_directions_y": "full_geometry_validity_mask",
        "full_ray_directions_z": "full_geometry_validity_mask",
        "conditioning_ray_directions_x": "conditioning_geometry_validity_mask",
        "conditioning_ray_directions_y": "conditioning_geometry_validity_mask",
        "conditioning_ray_directions_z": "conditioning_geometry_validity_mask",
        "image_jets_packed": "conditioning_geometry_validity_mask",
        "vggt_depth_metric": "conditioning_geometry_validity_mask",
        "vggt_confidence": "conditioning_geometry_validity_mask",
        "vggt_points_normalized": "conditioning_geometry_validity_mask",
        "ray_consistency": "conditioning_geometry_validity_mask",
        "full_packed_to_bvhw": "full_geometry_validity_mask",
        "conditioning_packed_to_bvhw": "conditioning_geometry_validity_mask",
        "ray_contact_depths": "contact_validity_mask",
        "ray_contact_positions_x": "contact_validity_mask",
        "ray_contact_positions_y": "contact_validity_mask",
        "ray_contact_positions_z": "contact_validity_mask",
        "ray_contact_weights": "contact_validity_mask",
        "features_coordinates": "feature_validity_mask",
        "features_positions_normalized": "feature_validity_mask",
        "features_values": "feature_validity_mask",
        "features_offsets": "feature_validity_mask",
        "ss_coordinates": "ss_validity_mask",
        "ss_positions_normalized": "ss_validity_mask",
        "ss_values": "ss_validity_mask",
        "ss_offsets": "ss_validity_mask",
        "voxel_points_optional": "voxel_validity_mask",
        "voxel_offsets_optional": "voxel_validity_mask",
    }
    logical_shapes = _logical_shapes(record)
    contracts: list[TensorContract] = []
    for field in fields(record):
        if field.name == "tensor_contracts":
            continue
        value = getattr(record, field.name)
        if isinstance(value, torch.Tensor):
            contracts.append(
                describe_tensor(
                    field.name,
                    value,
                    logical_shape=logical_shapes.get(field.name),
                    coordinate_chart=coordinate_charts.get(
                        field.name, "not-applicable"
                    ),
                    validity_mask=validity_masks.get(field.name),
                )
            )
    return tuple(contracts)


class Protocol1Loader:
    """Deterministic tolerant loader with two physically independent view banks."""

    def __init__(
        self,
        paths: PathConfig,
        runtime: RuntimeConfig,
        vggt_bridge: VGGTGeometryBridge,
    ) -> None:
        runtime.validate()
        paths.validate()
        self.paths = paths
        self.runtime = runtime
        self.vggt_bridge = vggt_bridge
        self.schema = discover_artifact_schema(paths.dataset_root)
        self.manifest = build_uid_manifest(self.schema)
        self._entries = {entry.uid: entry for entry in self.manifest.entries}

    def _select(self, uids: Sequence[str]) -> tuple[UIDArtifacts, ...]:
        if not uids:
            raise ArtifactSchemaError(
                "field=uids; observed count=0; required invariant=nonempty batch"
            )
        if list(uids) != sorted(uids, key=lambda uid: uid.encode()):
            raise ArtifactSchemaError(
                f"field=uids; observed order={list(uids)}; "
                "required invariant=bytewise lexicographic"
            )
        missing = [uid for uid in uids if uid not in self._entries]
        if missing:
            raise ArtifactSchemaError(
                f"field=uids; observed unknown={missing}; "
                "required invariant=member of retained active manifest"
            )
        return tuple(self._entries[uid] for uid in uids)

    def load(
        self,
        uids: Sequence[str],
        *,
        ss_projection: torch.Tensor,
        ss_bias: torch.Tensor,
        depth_interval: tuple[float, float],
    ) -> Protocol1Batch:
        """Lift independent full/conditioning banks through one shared metric chart."""
        entries = self._select(uids)
        device = torch.device(self.runtime.device)
        if device.type != "cuda":
            raise TensorLayoutError(
                f"field=runtime.device; observed={device}; required invariant=CUDA"
            )
        if not torch.cuda.is_available():
            raise TensorLayoutError(
                f"field=CUDA availability; observed=False; requested device={device}; "
                "required invariant=available explicit device"
            )

        boxes: list[BoundingBox] = []
        full_banks: list[ImageBank] = []
        conditioning_banks: list[ImageBank] = []
        full_transforms: list[TransformBank] = []
        conditioning_transforms: list[TransformBank] = []
        charts: list[CoordinateChart] = []
        affine_validity: list[bool] = []
        for entry in entries:
            box = parse_bounding_box_tolerant(entry.bounding_box)
            full_bank = decode_full_image_bank(
                entry.renders, self.runtime.expected_full_views
            )
            conditioning_bank = decode_conditioning_image_bank(
                entry.renders_cond, self.runtime.expected_conditioning_views
            )
            full_transform = parse_transform_bank_tolerant(
                entry.transforms,
                (_FULL_WIDTH, _FULL_HEIGHT),
                self.runtime.expected_full_views,
                self.runtime.rotation_tolerance,
                self.runtime.homogeneous_tolerance,
            )
            conditioning_transform = parse_transform_bank_tolerant(
                entry.conditioning_transforms,
                (_CONDITIONING_SOURCE_WIDTH, _CONDITIONING_SOURCE_HEIGHT),
                self.runtime.expected_conditioning_views,
                self.runtime.rotation_tolerance,
                self.runtime.homogeneous_tolerance,
            )
            artifact_affine, affine_valid = _choose_shared_affine(
                full_transform, conditioning_transform
            )
            boxes.append(box)
            full_banks.append(full_bank)
            conditioning_banks.append(conditioning_bank)
            full_transforms.append(full_transform)
            conditioning_transforms.append(conditioning_transform)
            charts.append(compose_coordinate_chart(artifact_affine, box))
            affine_validity.append(affine_valid)

        batch_size = len(entries)
        full_images = _copy_image_banks(
            full_banks,
            self.runtime.expected_full_views,
            _FULL_HEIGHT,
            _FULL_WIDTH,
        )
        conditioning_images_host = _copy_image_banks(
            conditioning_banks,
            self.runtime.expected_conditioning_views,
            _CONDITIONING_SOURCE_HEIGHT,
            _CONDITIONING_SOURCE_WIDTH,
        )
        conditioning_images = asynchronous_to(
            conditioning_images_host,
            device,
            torch.bfloat16,
            channels_last=True,
        ).div_(255.0)
        conditioning_images = functional.interpolate(
            conditioning_images.float(),
            size=(_CONDITIONING_HEIGHT, _CONDITIONING_WIDTH),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp_(0.0, 1.0).to(torch.bfloat16).contiguous(
            memory_format=torch.channels_last
        )

        features = _pin_archive(
            load_feature_archives([entry.features for entry in entries])
        )
        ss = _pin_archive(load_ss_archives([entry.ss_latents for entry in entries]))
        box_validity = torch.tensor(
            [box.valid for box in boxes], dtype=torch.bool
        )
        full_image_validity = torch.stack(
            [bank.validity_mask for bank in full_banks]
        ).contiguous()
        conditioning_image_validity = torch.stack(
            [bank.validity_mask for bank in conditioning_banks]
        ).contiguous()
        full_camera_validity = torch.stack(
            [bank.camera_validity_mask for bank in full_transforms]
        ).contiguous()
        conditioning_camera_validity = torch.stack(
            [bank.camera_validity_mask for bank in conditioning_transforms]
        ).contiguous()
        full_geometry_validity = (
            full_image_validity
            & full_camera_validity
            & box_validity[:, None]
        ).contiguous()
        conditioning_geometry_validity = (
            conditioning_image_validity
            & conditioning_camera_validity
            & box_validity[:, None]
        ).contiguous()
        for batch in range(batch_size):
            if int(conditioning_geometry_validity[batch].sum().item()) < 3:
                conditioning_geometry_validity[batch].zero_()

        full_normalized = [
            normalize_cameras(transform, chart)
            for transform, chart in zip(full_transforms, charts)
        ]
        conditioning_normalized = [
            normalize_cameras(transform, chart)
            for transform, chart in zip(conditioning_transforms, charts)
        ]

        full_direction_rows: list[torch.Tensor] = []
        conditioning_direction_rows: list[torch.Tensor] = []
        conditioning_ray_bundles: list[RayBundle] = []
        conditioning_ray_intrinsics: list[torch.Tensor] = []
        for batch, (full_camera, conditioning_camera, chart) in enumerate(
            zip(full_normalized, conditioning_normalized, charts)
        ):
            full_direction_rows.append(
                _slabbed_rays(
                    full_camera,
                    chart,
                    full_geometry_validity[batch],
                    _FULL_HEIGHT,
                    _FULL_WIDTH,
                    self.runtime.image_slab_size,
                    self.runtime.direction_epsilon,
                    device,
                )
            )
            scaled_intrinsics = conditioning_camera.intrinsics.clone()
            scaled_intrinsics[:, 0] *= (
                _CONDITIONING_WIDTH / _CONDITIONING_SOURCE_WIDTH
            )
            scaled_intrinsics[:, 1] *= (
                _CONDITIONING_HEIGHT / _CONDITIONING_SOURCE_HEIGHT
            )
            conditioning_ray_intrinsics.append(scaled_intrinsics.contiguous())
            rays = metric_normalized_rays(
                scaled_intrinsics.to(device),
                conditioning_camera.camera_to_world_artifact_cv.to(device),
                chart.artifact_to_normalized.to(device),
                chart.metric.to(device),
                _CONDITIONING_HEIGHT,
                _CONDITIONING_WIDTH,
                self.runtime.direction_epsilon,
            )
            view_mask = conditioning_geometry_validity[batch].to(device)
            masked_directions = (
                rays.directions * view_mask[:, None, None, None]
            ).contiguous()
            conditioning_direction_rows.append(
                masked_directions.reshape(-1, 3).contiguous()
            )
            conditioning_ray_bundles.append(
                RayBundle(
                    (rays.centers * view_mask[:, None]).contiguous(),
                    masked_directions,
                    (
                        rays.q_normalized * view_mask[:, None, None, None]
                    ).contiguous(),
                    (
                        rays.metric_norm * view_mask[:, None, None]
                    ).contiguous(),
                )
            )

        full_direction = torch.cat(full_direction_rows, dim=0).contiguous()
        conditioning_direction = torch.cat(
            conditioning_direction_rows, dim=0
        ).contiguous()
        conditioning_rows_per_uid = (
            self.runtime.expected_conditioning_views
            * _CONDITIONING_HEIGHT
            * _CONDITIONING_WIDTH
        )
        vggt_depth_rows: list[torch.Tensor] = []
        vggt_confidence_rows: list[torch.Tensor] = []
        vggt_point_rows: list[torch.Tensor] = []
        consistency_rows: list[torch.Tensor] = []
        image_jet_rows: list[torch.Tensor] = []
        contact_validity_rows: list[torch.Tensor] = []
        contact_depth_rows: list[torch.Tensor] = []
        contact_position_x_rows: list[torch.Tensor] = []
        contact_position_y_rows: list[torch.Tensor] = []
        contact_position_z_rows: list[torch.Tensor] = []
        contact_weight_rows: list[torch.Tensor] = []
        ss_projection_device = ss_projection.to(device=device, dtype=torch.float32)
        ss_bias_device = ss_bias.to(device=device, dtype=torch.float32)

        for batch, (camera, rays, chart) in enumerate(
            zip(conditioning_normalized, conditioning_ray_bundles, charts)
        ):
            view_count = self.runtime.expected_conditioning_views
            depth = torch.zeros(
                (view_count, _CONDITIONING_HEIGHT, _CONDITIONING_WIDTH),
                dtype=torch.float32,
                device=device,
            )
            confidence = torch.zeros_like(depth)
            consistency = torch.zeros_like(depth)
            points = torch.zeros(
                (
                    view_count,
                    _CONDITIONING_HEIGHT,
                    _CONDITIONING_WIDTH,
                    3,
                ),
                dtype=torch.float32,
                device=device,
            )
            valid_views = torch.nonzero(
                conditioning_geometry_validity[batch], as_tuple=False
            ).flatten()
            if valid_views.numel() >= 3:
                selected = valid_views.to(device)
                image_start = batch * view_count
                batch_images = conditioning_images[
                    image_start : image_start + view_count
                ]
                selected_camera = NormalizedCameras(
                    camera.camera_to_world_artifact_cv.to(device).index_select(
                        0, selected
                    ),
                    camera.camera_to_world_normalized_cv.to(device).index_select(
                        0, selected
                    ),
                    camera.centers_normalized.to(device).index_select(0, selected),
                    conditioning_ray_intrinsics[batch].to(device).index_select(
                        0, selected
                    ),
                )
                selected_rays = RayBundle(
                    rays.centers.index_select(0, selected),
                    rays.directions.index_select(0, selected),
                    rays.q_normalized.index_select(0, selected),
                    rays.metric_norm.index_select(0, selected),
                )
                geometry = self.vggt_bridge.infer(
                    batch_images.index_select(0, selected),
                    selected_camera,
                    selected_rays,
                    chart,
                    ray_sigma=self.runtime.ray_consistency_sigma,
                )
                depth.index_copy_(0, selected, geometry.depth_metric)
                confidence.index_copy_(0, selected, geometry.confidence)
                consistency.index_copy_(0, selected, geometry.ray_consistency)
                points.index_copy_(0, selected, geometry.points_normalized)

            image_start = batch * view_count
            batch_images = conditioning_images[
                image_start : image_start + view_count
            ]
            geometry_mask_device = conditioning_geometry_validity[batch].to(device)
            jets = pack_second_image_jets(
                batch_images[:, :3],
                depth,
                confidence,
                consistency,
                geometry_mask_device,
            )
            jets_view = jets.view(
                view_count,
                _CONDITIONING_HEIGHT,
                _CONDITIONING_WIDTH,
                32,
            )
            jets_view[~geometry_mask_device] = 0

            flat_depth = depth.reshape(-1).contiguous()
            flat_confidence = confidence.reshape(-1).contiguous()
            flat_directions = rays.directions.reshape(-1, 3).contiguous()
            flat_centers = (
                rays.centers[:, None, None, :]
                .expand(
                    -1,
                    _CONDITIONING_HEIGHT,
                    _CONDITIONING_WIDTH,
                    -1,
                )
                .reshape(-1, 3)
                .contiguous()
            )
            geometry_pixel_mask = (
                geometry_mask_device[:, None, None]
                .expand(
                    -1, _CONDITIONING_HEIGHT, _CONDITIONING_WIDTH
                )
                .reshape(-1)
            )
            lower, upper = depth_interval
            reliable = (
                (flat_confidence >= self.runtime.depth_reliable_threshold)
                & torch.isfinite(flat_depth)
                & (flat_depth >= lower)
                & (flat_depth <= upper)
            )
            prior_available = bool(ss.validity_mask[batch].item())
            contact_validity = (
                geometry_pixel_mask
                & (reliable | prior_available)
            ).contiguous()
            contact_indices = torch.nonzero(
                contact_validity, as_tuple=False
            ).flatten()
            order = self.runtime.quadrature_order
            contact_depth = torch.zeros(
                (conditioning_rows_per_uid, order),
                dtype=torch.float32,
                device=device,
            )
            contact_x = torch.zeros_like(contact_depth)
            contact_y = torch.zeros_like(contact_depth)
            contact_z = torch.zeros_like(contact_depth)
            contact_weights = torch.zeros_like(contact_depth)
            ss_start = int(ss.offsets[batch].item())
            ss_end = int(ss.offsets[batch + 1].item())
            anchor_positions = ss.positions_normalized[ss_start:ss_end].to(
                device, non_blocking=True
            )
            anchor_values = ss.values[ss_start:ss_end].to(
                device, non_blocking=True
            )
            anchor_weight = sparse_anchor_weights(
                anchor_values, ss_projection_device, ss_bias_device
            )
            for start in range(
                0, contact_indices.numel(), self.runtime.contact_ray_chunk_size
            ):
                selected = contact_indices[
                    start : start + self.runtime.contact_ray_chunk_size
                ]
                contact = build_contact_quadrature(
                    flat_centers.index_select(0, selected),
                    flat_directions.index_select(0, selected),
                    flat_depth.index_select(0, selected),
                    flat_confidence.index_select(0, selected),
                    anchor_positions,
                    anchor_weight,
                    chart.metric.to(device),
                    order=order,
                    sigma_min=self.runtime.sigma_min,
                    sigma_max=self.runtime.sigma_max,
                    confidence_lambda=self.runtime.confidence_lambda,
                    reliable_threshold=self.runtime.depth_reliable_threshold,
                    support=self.runtime.prior_support,
                    depth_interval=depth_interval,
                    epsilon=self.runtime.prior_epsilon,
                )
                contact_depth.index_copy_(0, selected, contact.depths)
                contact_x.index_copy_(
                    0, selected, contact.positions_x.view(-1, order)
                )
                contact_y.index_copy_(
                    0, selected, contact.positions_y.view(-1, order)
                )
                contact_z.index_copy_(
                    0, selected, contact.positions_z.view(-1, order)
                )
                contact_weights.index_copy_(
                    0, selected, contact.weights.view(-1, order)
                )

            vggt_depth_rows.append(flat_depth)
            vggt_confidence_rows.append(flat_confidence)
            vggt_point_rows.append(points.reshape(-1, 3).contiguous())
            consistency_rows.append(consistency.reshape(-1).contiguous())
            image_jet_rows.append(jets_view.reshape(-1, 32).contiguous())
            contact_validity_rows.append(contact_validity)
            contact_depth_rows.append(contact_depth)
            contact_position_x_rows.append(contact_x.reshape(-1).contiguous())
            contact_position_y_rows.append(contact_y.reshape(-1).contiguous())
            contact_position_z_rows.append(contact_z.reshape(-1).contiguous())
            contact_weight_rows.append(contact_weights.reshape(-1).contiguous())

        voxel = load_optional_voxels(
            [entry.voxels for entry in entries],
            [chart.artifact_to_normalized for chart in charts],
        )
        voxel_validity = (voxel.present & box_validity).contiguous()
        full_view_indices = torch.arange(
            self.runtime.expected_full_views, dtype=torch.int32
        ).expand(batch_size, -1).clone().contiguous()
        conditioning_view_indices = torch.arange(
            self.runtime.expected_conditioning_views, dtype=torch.int32
        ).expand(batch_size, -1).clone().contiguous()
        provisional = Protocol1Batch(
            uids=tuple(uids),
            full_ray_offsets=_fixed_offsets(
                batch_size,
                self.runtime.expected_full_views,
                _FULL_HEIGHT,
                _FULL_WIDTH,
            ),
            conditioning_ray_offsets=_fixed_offsets(
                batch_size,
                self.runtime.expected_conditioning_views,
                _CONDITIONING_HEIGHT,
                _CONDITIONING_WIDTH,
            ),
            artifact_schema=self.schema,
            dataset_physical_root=self.schema.dataset_physical_root,
            full_view_indices=full_view_indices,
            conditioning_view_indices=conditioning_view_indices,
            full_image_validity_mask=full_image_validity,
            conditioning_image_validity_mask=conditioning_image_validity,
            full_camera_validity_mask=full_camera_validity,
            conditioning_camera_validity_mask=conditioning_camera_validity,
            full_geometry_validity_mask=full_geometry_validity,
            conditioning_geometry_validity_mask=conditioning_geometry_validity,
            box_validity_mask=box_validity,
            artifact_affine_validity_mask=torch.tensor(
                affine_validity, dtype=torch.bool
            ),
            feature_validity_mask=features.validity_mask,
            ss_validity_mask=ss.validity_mask,
            voxel_validity_mask=voxel_validity,
            contact_validity_mask=torch.cat(
                contact_validity_rows, dim=0
            ).contiguous(),
            full_images_host_pinned=full_images,
            conditioning_images_host_pinned=conditioning_images_host,
            conditioning_images_cuda=conditioning_images,
            full_extrinsics_raw=torch.stack(
                [item.camera_to_world_cv for item in full_transforms]
            ).contiguous(),
            full_extrinsics_normalized=torch.stack(
                [item.camera_to_world_normalized_cv for item in full_normalized]
            ).contiguous(),
            full_intrinsics=torch.stack(
                [item.intrinsics for item in full_transforms]
            ).contiguous(),
            conditioning_extrinsics_raw=torch.stack(
                [item.camera_to_world_cv for item in conditioning_transforms]
            ).contiguous(),
            conditioning_extrinsics_normalized=torch.stack(
                [
                    item.camera_to_world_normalized_cv
                    for item in conditioning_normalized
                ]
            ).contiguous(),
            conditioning_source_intrinsics=torch.stack(
                [item.intrinsics for item in conditioning_transforms]
            ).contiguous(),
            conditioning_intrinsics=torch.stack(
                conditioning_ray_intrinsics
            ).contiguous(),
            artifact_affine=torch.stack(
                [chart.artifact_affine for chart in charts]
            ).contiguous(),
            raw_to_normalized_affine=torch.stack(
                [chart.raw_to_normalized for chart in charts]
            ).contiguous(),
            box_min=torch.stack([box.minimum for box in boxes]).contiguous(),
            box_max=torch.stack([box.maximum for box in boxes]).contiguous(),
            box_center=torch.stack([box.center for box in boxes]).contiguous(),
            box_half_extent=torch.stack(
                [box.half_extent for box in boxes]
            ).contiguous(),
            box_metric=torch.stack([box.metric for box in boxes]).contiguous(),
            box_metric_inverse=torch.stack(
                [box.metric_inverse for box in boxes]
            ).contiguous(),
            box_volume_jacobian=torch.stack(
                [box.volume_jacobian for box in boxes]
            ).contiguous(),
            full_camera_centers_normalized=torch.stack(
                [item.centers_normalized for item in full_normalized]
            ).contiguous(),
            conditioning_camera_centers_normalized=torch.stack(
                [item.centers_normalized for item in conditioning_normalized]
            ).contiguous(),
            full_ray_directions_x=full_direction[:, 0].contiguous(),
            full_ray_directions_y=full_direction[:, 1].contiguous(),
            full_ray_directions_z=full_direction[:, 2].contiguous(),
            conditioning_ray_directions_x=conditioning_direction[
                :, 0
            ].contiguous(),
            conditioning_ray_directions_y=conditioning_direction[
                :, 1
            ].contiguous(),
            conditioning_ray_directions_z=conditioning_direction[
                :, 2
            ].contiguous(),
            image_jets_packed=torch.cat(image_jet_rows, dim=0).contiguous(),
            vggt_depth_metric=torch.cat(
                vggt_depth_rows, dim=0
            ).contiguous(),
            vggt_confidence=torch.cat(
                vggt_confidence_rows, dim=0
            ).contiguous(),
            vggt_points_normalized=torch.cat(
                vggt_point_rows, dim=0
            ).contiguous(),
            ray_consistency=torch.cat(
                consistency_rows, dim=0
            ).contiguous(),
            full_packed_to_bvhw=torch.cat(
                [
                    _ray_index_map(
                        batch,
                        self.runtime.expected_full_views,
                        _FULL_HEIGHT,
                        _FULL_WIDTH,
                    )
                    for batch in range(batch_size)
                ],
                dim=0,
            ).contiguous(),
            conditioning_packed_to_bvhw=torch.cat(
                [
                    _ray_index_map(
                        batch,
                        self.runtime.expected_conditioning_views,
                        _CONDITIONING_HEIGHT,
                        _CONDITIONING_WIDTH,
                    )
                    for batch in range(batch_size)
                ],
                dim=0,
            ).contiguous(),
            ray_contact_depths=torch.cat(
                contact_depth_rows, dim=0
            ).contiguous(),
            ray_contact_positions_x=torch.cat(
                contact_position_x_rows, dim=0
            ).contiguous(),
            ray_contact_positions_y=torch.cat(
                contact_position_y_rows, dim=0
            ).contiguous(),
            ray_contact_positions_z=torch.cat(
                contact_position_z_rows, dim=0
            ).contiguous(),
            ray_contact_weights=torch.cat(
                contact_weight_rows, dim=0
            ).contiguous(),
            features_coordinates=features.coordinates,
            features_positions_normalized=features.positions_normalized,
            features_values=features.values,
            features_offsets=features.offsets,
            ss_coordinates=ss.coordinates,
            ss_positions_normalized=ss.positions_normalized,
            ss_values=ss.values,
            ss_offsets=ss.offsets,
            voxel_points_optional=voxel.points,
            voxel_offsets_optional=voxel.offsets,
            tensor_contracts=(),
        )
        return replace(provisional, tensor_contracts=_tensor_contracts(provisional))
