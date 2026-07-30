import torch

from second_jet_contact_measure.extraction.active_support import select_active_support


def test_active_support_threshold_and_lexicographic_order():
    mass = torch.zeros(1, 2, 2, 3)
    mass[0, 1, 0, 2] = 2
    mass[0, 0, 1, 1] = 3
    confidence = torch.ones_like(mass)
    result = select_active_support(
        mass,
        confidence,
        cell_volume=0.5,
        mass_threshold=0.75,
        confidence_threshold=0.5,
    )
    assert torch.equal(
        result.coordinates,
        torch.tensor([[0, 0, 1, 1], [0, 1, 0, 2]], dtype=torch.int32),
    )
