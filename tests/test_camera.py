import torch

from second_jet_contact_measure.data.bounding_box import parse_bounding_box
from second_jet_contact_measure.data.transforms import parse_transform_bank
from second_jet_contact_measure.geometry.camera import invert_rigid, normalize_cameras
from second_jet_contact_measure.geometry.coordinate_chart import compose_coordinate_chart


def test_rigid_inverse_and_normalized_center(representative):
    bank = parse_transform_bank(representative.transforms, (512, 512))
    box = parse_bounding_box(representative.bounding_box)
    chart = compose_coordinate_chart(bank.artifact_affine, box)
    world_to_camera = invert_rigid(bank.camera_to_world_cv[:3])
    identity = world_to_camera @ bank.camera_to_world_cv[:3]
    assert torch.allclose(identity, torch.eye(4).expand(3, 4, 4), atol=2.0e-5)
    normalized = normalize_cameras(bank, chart)
    expected = (
        bank.camera_to_world_cv[:, :3, 3] @ chart.artifact_to_normalized[:3, :3].T
        + chart.artifact_to_normalized[:3, 3]
    )
    assert torch.allclose(normalized.centers_normalized, expected)
