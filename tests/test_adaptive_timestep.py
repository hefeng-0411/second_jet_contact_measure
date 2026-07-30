from second_jet_contact_measure.optimization.adaptive_timestep import (
    AdaptiveTimestepController,
)


def test_adaptive_timestep_obeys_energy_law_and_bounds():
    controller = AdaptiveTimestepController(0.01, 0.1)
    grown = controller.decide(
        0.02,
        energy_before=1.0,
        energy_after=0.98,
        dissipation=1.0,
        residual_norm=1.0e-8,
        newton_iterations=1,
        converged=True,
    )
    assert grown.proposed == 0.025
    shrunk = controller.decide(
        0.02,
        energy_before=1.0,
        energy_after=1.1,
        dissipation=1.0,
        residual_norm=1.0,
        newton_iterations=7,
        converged=False,
    )
    assert shrunk.proposed == 0.01
