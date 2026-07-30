import torch

from second_jet_contact_measure.optimization.tensor_ring_rank import (
    effective_rank,
    round_tensor_ring,
)
from second_jet_contact_measure.tensor_ring.contraction import contract_log_density

from .protocol6_helpers import ring_state_and_inputs


def test_rank_expansion_preserves_function_and_spectrum_rule():
    assert effective_rank(torch.tensor([8.0, 1.0, 0.1]), 0.95) == 2
    state, inputs = ring_state_and_inputs()
    baseline = contract_log_density(state, inputs).log_density
    expanded = round_tensor_ring(state, (3, 3, 3))
    observed = contract_log_density(expanded.state, inputs).log_density
    relative = torch.linalg.vector_norm(observed - baseline) / (
        1 + torch.linalg.vector_norm(baseline)
    )
    assert float(relative) < 1.0e-6
    assert expanded.new_ranks == (3, 3, 3)
