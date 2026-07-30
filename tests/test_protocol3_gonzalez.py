import torch

from second_jet_contact_measure.solver.gonzalez import (
    apply_discrete_gradient_minus,
    apply_discrete_gradient_plus,
    gonzalez_data,
)
from second_jet_contact_measure.solver.jacobian_actions import (
    apply_F_minus,
    apply_F_plus,
)
from second_jet_contact_measure.solver.residual import evaluate_residual
from second_jet_contact_measure.solver.structured_state import (
    add,
    add_scaled,
    norm,
    scale,
    subtract,
)

from .protocol3_helpers import energy_model, operator_model, random_state


def _relative(observed, expected):
    return float(2.0 * norm(subtract(observed, expected)) / (1.0 + norm(expected)))


def test_gonzalez_chain_identity():
    minus = random_state(10)
    plus = add(minus, random_state(11, 0.01))
    data = gonzalez_data(energy_model(), minus, plus)
    assert float(data.chain_defect) < 1.0e-5


def test_discrete_gradient_plus_and_minus_finite_difference():
    energy = energy_model()
    minus = random_state(12)
    plus = add(minus, random_state(13, 0.01))
    direction = random_state(14, 0.02)
    data = gonzalez_data(energy, minus, plus)
    step = 1.0e-3
    analytical_plus = apply_discrete_gradient_plus(
        energy, data, direction
    )
    plus_fd = scale(
        subtract(
            gonzalez_data(
                energy, minus, add_scaled(plus, direction, step)
            ).discrete_gradient,
            gonzalez_data(
                energy, minus, add_scaled(plus, direction, -step)
            ).discrete_gradient,
        ),
        1.0 / (2.0 * step),
    )
    analytical_minus = apply_discrete_gradient_minus(
        energy, data, direction
    )
    minus_fd = scale(
        subtract(
            gonzalez_data(
                energy, add_scaled(minus, direction, step), plus
            ).discrete_gradient,
            gonzalez_data(
                energy, add_scaled(minus, direction, -step), plus
            ).discrete_gradient,
        ),
        1.0 / (2.0 * step),
    )
    assert _relative(analytical_plus, plus_fd) < 1.0e-4
    assert _relative(analytical_minus, minus_fd) < 1.0e-4


def test_residual_plus_and_minus_finite_difference():
    energy = energy_model()
    operator = operator_model()
    minus = random_state(15)
    plus = add(minus, random_state(16, 0.01))
    direction = random_state(17, 0.02)
    step = 1.0e-3
    time_step = 0.03
    analytical_plus = apply_F_plus(
        plus, minus, direction, time_step, energy, operator
    )
    plus_fd = scale(
        subtract(
            evaluate_residual(
                add_scaled(plus, direction, step),
                minus,
                time_step,
                energy,
                operator,
            ).value,
            evaluate_residual(
                add_scaled(plus, direction, -step),
                minus,
                time_step,
                energy,
                operator,
            ).value,
        ),
        1.0 / (2.0 * step),
    )
    analytical_minus = apply_F_minus(
        plus, minus, direction, time_step, energy, operator
    )
    minus_fd = scale(
        subtract(
            evaluate_residual(
                plus,
                add_scaled(minus, direction, step),
                time_step,
                energy,
                operator,
            ).value,
            evaluate_residual(
                plus,
                add_scaled(minus, direction, -step),
                time_step,
                energy,
                operator,
            ).value,
        ),
        1.0 / (2.0 * step),
    )
    assert _relative(analytical_plus, plus_fd) < 1.0e-4
    assert _relative(analytical_minus, minus_fd) < 1.0e-4
