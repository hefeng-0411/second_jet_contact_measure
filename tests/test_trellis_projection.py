import torch

from second_jet_contact_measure.extraction.trellis_projection import project_trellis


def test_trellis_projection_shapes_dtypes_and_reprojection():
    coordinates = torch.tensor([[0, 1, 2, 3], [0, 2, 3, 4]], dtype=torch.int32)
    feature_map = torch.randn(6, 3)
    structure_map = torch.randn(5, 3)
    feature_channels = torch.randn(2, 6)
    structure_channels = torch.randn(2, 5)
    feature_anchors = feature_channels @ feature_map
    structure_anchors = structure_channels @ structure_map
    result = project_trellis(
        coordinates,
        feature_anchors,
        structure_anchors,
        feature_map,
        structure_map,
    )
    assert result.features.dtype == torch.bfloat16
    assert result.structure_latents.dtype == torch.bfloat16
    assert result.features.shape == (2, 6)
    assert result.structure_latents.shape == (2, 5)
    assert result.feature_residual < 1.0e-5
    assert result.structure_residual < 1.0e-5
