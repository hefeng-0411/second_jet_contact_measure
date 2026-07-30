import torch

from second_jet_contact_measure.energy.total import EnergyWeights, TotalEnergy
from second_jet_contact_measure.metriplectic.operator import (
    MetriplecticOperator,
    OperatorConfig,
)
from second_jet_contact_measure.solver.newton import NewtonOptions
from second_jet_contact_measure.solver.structured_state import StructuredState
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout


def small_layout() -> TensorRingLayout:
    return TensorRingLayout(1, (4, 4, 4), 3, 3, 3, (2, 2, 2))


def random_state(seed: int, scale: float = 0.03, device="cpu") -> StructuredState:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    layout = small_layout()
    return StructuredState(
        layout,
        *(
            (scale * torch.randn(shape, generator=generator)).to(device)
            for shape in layout.core_shapes.values()
        ),
    ).masked()


def energy_model() -> TotalEnergy:
    return TotalEnergy(
        EnergyWeights(
            observation=0.0,
            gauss_codazzi=2.0e-3,
            metric=1.0e-3,
            curvature=2.0e-3,
            appearance=2.0e-3,
            feature_anchor=0.0,
            structure_anchor=0.0,
            hamiltonian=1.0e-2,
        )
    )


def operator_model() -> MetriplecticOperator:
    return MetriplecticOperator(
        OperatorConfig(
            skew_scale=0.08,
            lower_scale=0.04,
            diagonal_raw=-0.5,
            epsilon_l=1.0e-3,
            epsilon_m=1.0e-4,
        )
    )


def solver_options() -> NewtonOptions:
    return NewtonOptions(
        tolerance=1.0e-6,
        max_iterations=6,
        line_search_levels=8,
        gmres_tolerance=1.0e-5,
        gmres_restart=10,
        gmres_max_iterations=40,
    )
