import torch

from second_jet_contact_measure.optimization.tensor_ring_gauge import (
    balance_tensor_ring,
)
from second_jet_contact_measure.tensor_ring.contraction import contract_log_density

from .protocol6_helpers import ring_state_and_inputs


def test_tensor_ring_qr_gauge_preserves_contraction_and_improves_conditioning():
    state, inputs = ring_state_and_inputs()
    before = contract_log_density(state, inputs).log_density
    result = balance_tensor_ring(state)
    after = contract_log_density(result.state, inputs).log_density
    relative = torch.linalg.vector_norm(after - before) / (
        1 + torch.linalg.vector_norm(before)
    )
    assert float(relative) < 1.0e-6
    assert max(result.condition_numbers_after) <= max(
        result.condition_numbers_before
    )
