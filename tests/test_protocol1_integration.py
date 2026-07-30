import torch

from second_jet_contact_measure.data.bounding_box import parse_bounding_box
from second_jet_contact_measure.data.ply_support import read_ply_positions
from second_jet_contact_measure.data.sparse_archives import (
    load_feature_archives,
    load_ss_archives,
)
from second_jet_contact_measure.data.transforms import parse_transform_bank
from second_jet_contact_measure.geometry.coordinate_chart import compose_coordinate_chart
from second_jet_contact_measure.geometry.rays import metric_normalized_rays


def test_physical_uid_reference_path_to_sparse_geometry(representative):
    box = parse_bounding_box(representative.bounding_box)
    transforms = parse_transform_bank(representative.transforms, (512, 512))
    chart = compose_coordinate_chart(transforms.artifact_affine, box)
    rays = metric_normalized_rays(
        transforms.intrinsics[:1],
        transforms.camera_to_world_cv[:1],
        chart.artifact_to_normalized,
        chart.metric,
        4,
        5,
    )
    features = load_feature_archives([representative.features])
    ss = load_ss_archives([representative.ss_latents])
    voxels = read_ply_positions(representative.voxels)
    normalized_voxels = chart.artifact_points_to_normalized(voxels)
    assert rays.directions.shape == (1, 4, 5, 3)
    assert features.values.shape[0] == voxels.shape[0]
    assert ss.values.shape == (4096, 16)
    assert torch.isfinite(normalized_voxels).all()


def test_independent_camera_banks_share_one_metric_chart(representative):
    box = parse_bounding_box(representative.bounding_box)
    full = parse_transform_bank(representative.transforms, (512, 512))
    conditioning = parse_transform_bank(
        representative.conditioning_transforms, (1024, 1024)
    )
    assert torch.allclose(full.artifact_affine, conditioning.artifact_affine)
    chart = compose_coordinate_chart(full.artifact_affine, box)
    full_rays = metric_normalized_rays(
        full.intrinsics[:1],
        full.camera_to_world_cv[:1],
        chart.artifact_to_normalized,
        chart.metric,
        3,
        4,
    )
    conditioning_rays = metric_normalized_rays(
        conditioning.intrinsics[:1],
        conditioning.camera_to_world_cv[:1],
        chart.artifact_to_normalized,
        chart.metric,
        3,
        4,
    )
    for directions in (full_rays.directions, conditioning_rays.directions):
        norm = torch.einsum(
            "vhwi,ij,vhwj->vhw", directions, chart.metric, directions
        )
        assert torch.allclose(norm, torch.ones_like(norm), atol=1.0e-5)
