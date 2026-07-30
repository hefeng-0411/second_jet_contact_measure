import torch

from second_jet_contact_measure.data.bounding_box import parse_bounding_box
from second_jet_contact_measure.data.transforms import parse_transform_bank
from second_jet_contact_measure.geometry.coordinate_chart import compose_coordinate_chart
from second_jet_contact_measure.geometry.jacobian_checks import check_ray_jvp
from second_jet_contact_measure.geometry.rays import (
    metric_normalized_rays,
    ray_jvp,
    ray_vjp,
)


def test_metric_unit_and_jacobian(representative):
    bank = parse_transform_bank(representative.transforms, (512, 512))
    chart = compose_coordinate_chart(
        bank.artifact_affine, parse_bounding_box(representative.bounding_box)
    )
    rays = metric_normalized_rays(
        bank.intrinsics[:2],
        bank.camera_to_world_cv[:2],
        chart.artifact_to_normalized,
        chart.metric,
        7,
        9,
    )
    norm = torch.einsum(
        "vhwi,ij,vhwj->vhw", rays.directions, chart.metric, rays.directions
    )
    assert float((norm - 1.0).abs().max()) < 1.0e-5
    q = torch.tensor(
        [[0.4, -0.7, 1.3], [1.1, 0.2, -0.6]], dtype=torch.float64
    )
    vector = torch.tensor(
        [[-0.2, 0.8, 0.5], [0.7, -0.3, 0.4]], dtype=torch.float64
    )
    metric = chart.metric.double()
    check = check_ray_jvp(q, metric, vector, step=1.0e-4)
    assert check.relative < 1.0e-7
    cotangent = torch.tensor(
        [[0.3, 0.6, -0.4], [-0.8, 0.1, 0.9]], dtype=torch.float64
    )
    assert torch.allclose(
        (ray_jvp(q, metric, vector) * cotangent).sum(),
        (vector * ray_vjp(q, metric, cotangent)).sum(),
        atol=1.0e-10,
    )
