import pytest
import torch

from second_jet_contact_measure.solver.autograd_step import implicit_step_autograd
from second_jet_contact_measure.solver.gmres import gmres
from second_jet_contact_measure.solver.implicit_adjoint import implicit_adjoint
from second_jet_contact_measure.solver.jacobian_actions import (
    apply_F_minus,
    apply_F_plus,
)
from second_jet_contact_measure.solver.newton import implicit_newton_step
from second_jet_contact_measure.solver.structured_state import (
    StructuredState,
    add_scaled,
    inner,
    norm,
    scale,
    subtract,
)

from .protocol3_helpers import (
    energy_model,
    operator_model,
    random_state,
    solver_options,
)


def _implicit_jvp(state, result, direction, time_step, energy, operator, options):
    right = scale(
        apply_F_minus(
            result.state,
            state,
            direction,
            time_step,
            energy,
            operator,
            gonzalez_epsilon=options.gonzalez_epsilon,
        ),
        -1.0,
    )
    return gmres(
        lambda vector: apply_F_plus(
            result.state,
            state,
            vector,
            time_step,
            energy,
            operator,
            gonzalez_epsilon=options.gonzalez_epsilon,
        ),
        right,
        tolerance=options.gmres_tolerance,
        restart=options.gmres_restart,
        max_iterations=options.gmres_max_iterations,
    ).solution


def test_implicit_local_jacobian_and_adjoint():
    state = random_state(30)
    direction = random_state(31, 0.01)
    incoming = random_state(32, 0.02)
    energy = energy_model()
    operator = operator_model()
    options = solver_options()
    result = implicit_newton_step(
        state, 0.05, energy, operator, options=options
    )
    assert result.converged
    tangent = _implicit_jvp(
        state, result, direction, 0.05, energy, operator, options
    )
    finite_step = 5.0e-3
    plus_solve = implicit_newton_step(
        add_scaled(state, direction, finite_step),
        0.05,
        energy,
        operator,
        options=options,
    )
    minus_solve = implicit_newton_step(
        add_scaled(state, direction, -finite_step),
        0.05,
        energy,
        operator,
        options=options,
    )
    assert plus_solve.converged and minus_solve.converged
    finite = scale(
        subtract(plus_solve.state, minus_solve.state),
        1.0 / (2.0 * finite_step),
    )
    relative = 2.0 * norm(subtract(tangent, finite)) / (1.0 + norm(finite))
    assert float(relative) < 2.0e-3
    adjoint = implicit_adjoint(
        result.state,
        state,
        incoming,
        0.05,
        energy,
        operator,
        options=options,
    )
    assert adjoint.converged
    assert torch.allclose(
        inner(tangent, incoming),
        inner(direction, adjoint.state_minus_adjoint),
        atol=2.0e-5,
        rtol=2.0e-4,
    )


def test_custom_implicit_autograd_function():
    state = random_state(33)
    state = StructuredState(
        state.layout, *(core.detach().requires_grad_(True) for core in state.cores)
    )
    incoming = random_state(34, 0.02)
    time_step = torch.tensor(0.05, requires_grad=True)
    output = implicit_step_autograd(
        state,
        time_step,
        energy_model(),
        operator_model(),
        options=solver_options(),
    )
    inner(output, incoming).backward()
    assert all(core.grad is not None for core in state.cores)
    assert time_step.grad is not None and torch.isfinite(time_step.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_peak_forward_and_backward_memory():
    device = torch.device("cuda:0")
    state = random_state(35, device=device)
    state = StructuredState(
        state.layout, *(core.detach().requires_grad_(True) for core in state.cores)
    )
    incoming = random_state(36, 0.01, device=device)
    time_step = torch.tensor(0.03, device=device, requires_grad=True)
    torch.cuda.reset_peak_memory_stats(device)
    output = implicit_step_autograd(
        state,
        time_step,
        energy_model(),
        operator_model(),
        options=solver_options(),
    )
    inner(output, incoming).backward()
    peak = torch.cuda.max_memory_allocated(device)
    assert peak > 0
    assert peak < 2 * 1024**3
