import torch

from second_jet_contact_measure.solver.gmres import gmres
from second_jet_contact_measure.solver.implicit_step import (
    allocate_solver_buffers,
    implicit_step,
)
from second_jet_contact_measure.solver.structured_state import (
    StructuredState,
    inner,
    linear_combination,
    norm,
    subtract,
)

from .protocol3_helpers import (
    energy_model,
    operator_model,
    random_state,
    solver_options,
)


def test_gmres_against_small_dense_reference():
    template = random_state(20)
    basis = []
    sites = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0))
    for z, y, x in sites:
        vector = StructuredState.zeros(template.layout)
        vector.gx[0, z, y, x, 0] = 1.0
        basis.append(vector)
    matrix = torch.tensor(
        [
            [2.0, 0.1, 0.0, 0.0],
            [0.2, 1.8, 0.1, 0.0],
            [0.0, 0.1, 2.2, 0.2],
            [0.0, 0.0, 0.1, 1.7],
        ]
    )
    rhs_coefficients = torch.tensor([0.3, -0.2, 0.5, 0.1])
    rhs = linear_combination(basis, rhs_coefficients)

    def action(vector):
        coefficients = torch.stack([inner(item, vector) for item in basis])
        return linear_combination(basis, matrix @ coefficients)

    result = gmres(action, rhs, tolerance=1.0e-6, restart=4, max_iterations=8)
    dense = torch.linalg.solve(matrix, rhs_coefficients)
    expected = linear_combination(basis, dense)
    assert result.converged
    assert float(norm(subtract(result.solution, expected))) < 1.0e-5


def test_newton_energy_metric_and_determinism():
    state = random_state(21)
    energy = energy_model()
    operator = operator_model()
    options = solver_options()
    buffers = allocate_solver_buffers(state)
    first = implicit_step(
        state, 0.05, energy, operator, options=options, buffers=buffers
    )
    second = implicit_step(
        state, 0.05, energy, operator, options=options, buffers=buffers
    )
    assert first.converged and second.converged
    assert first.residual_norm <= options.tolerance
    assert first.energy_after <= first.energy_before + options.energy_tolerance
    assert energy.metric_valid(first.state)
    assert first.chain_defect < 1.0e-5
    assert first.skew_defect < 1.0e-5
    assert first.dissipation >= 0
    for left, right in zip(first.state.cores, second.state.cores):
        assert torch.equal(left, right)
