from second_jet_contact_measure.optimization.newton_forcing import (
    InexactNewtonForcing,
)


def test_inexact_newton_forcing_is_deterministic_and_bounded():
    forcing = InexactNewtonForcing()
    first = forcing.next(1.0, 0.1)
    second = forcing.next(1.0, 0.1)
    assert first == second
    assert forcing.minimum <= first <= forcing.maximum
    assert forcing.satisfied(0.01, 1.0, first)
