import torch

from second_jet_contact_measure.solver.structured_state import (
    StructuredState,
    add,
    inner,
    norm,
    scale,
    subtract,
)

from .protocol3_helpers import operator_model, random_state


def test_structured_state_algebra_and_masks():
    left = random_state(1)
    right = random_state(2)
    recovered = subtract(add(left, right), right)
    for observed, expected in zip(recovered.cores, left.cores):
        assert torch.allclose(observed, expected)
        assert observed.is_contiguous()
    assert torch.allclose(inner(left, right), inner(right, left))
    assert torch.allclose(norm(scale(left, 2.0)), 2.0 * norm(left))
    masks = left.layout.padded_masks()
    for core, name in zip(left.cores, ("Gx", "Gn", "GB", "Ga")):
        assert torch.count_nonzero(core[~masks[name]]) == 0


def test_skew_operator_adjoint_identity():
    state = random_state(3)
    left = random_state(4)
    right = random_state(5)
    operator = operator_model()
    defect = inner(left, operator.apply_J(state, right)) + inner(
        operator.apply_J(state, left), right
    )
    self_defect = inner(left, operator.apply_J(state, left))
    assert float(torch.abs(defect)) < 1.0e-6
    assert float(torch.abs(self_defect)) < 1.0e-6


def test_dissipative_operator_is_coercive():
    state = random_state(6)
    vector = random_state(7)
    operator = operator_model()
    quadratic = inner(vector, operator.apply_M(state, vector))
    floor = operator.coercivity_floor() * inner(vector, vector)
    assert float(quadratic - floor) >= -1.0e-7


def test_bf16_fp32_operator_parity():
    state = random_state(8)
    vector = random_state(9)
    operator = operator_model()
    reference = operator.apply_A(state, vector)
    rounded = StructuredState(
        state.layout,
        *(core.to(torch.bfloat16).float().contiguous() for core in state.cores),
    ).masked()
    observed = operator.apply_A(rounded, vector)
    relative = 2.0 * norm(subtract(reference, observed)) / (1.0 + norm(reference))
    assert float(relative) < 2.0e-3
