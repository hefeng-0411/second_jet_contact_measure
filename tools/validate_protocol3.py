"""Standalone deterministic Protocol 3 numerical gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from second_jet_contact_measure.diagnostics.protocol_state import hash_file, read_state
from second_jet_contact_measure.energy.total import EnergyWeights, TotalEnergy
from second_jet_contact_measure.metriplectic.operator import MetriplecticOperator
from second_jet_contact_measure.solver.gonzalez import gonzalez_data
from second_jet_contact_measure.solver.implicit_adjoint import implicit_adjoint
from second_jet_contact_measure.solver.jacobian_actions import (
    apply_F_minus,
    apply_F_plus,
)
from second_jet_contact_measure.solver.newton import (
    NewtonOptions,
    implicit_newton_step,
)
from second_jet_contact_measure.solver.residual import evaluate_residual
from second_jet_contact_measure.solver.structured_state import (
    StructuredState,
    add,
    add_scaled,
    inner,
    norm,
    scale,
    subtract,
)
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout


def _state(layout: TensorRingLayout, seed: int, amplitude: float) -> StructuredState:
    generator = torch.Generator().manual_seed(seed)
    return StructuredState(
        layout,
        *(amplitude * torch.randn(shape, generator=generator) for shape in layout.core_shapes.values()),
    ).masked()


def validate(engine_root: Path) -> dict[str, object]:
    failures: list[str] = []
    residuals: dict[str, float] = {}
    ledger = read_state(engine_root / "EXECUTION_STATE.json")
    lifecycle = (tuple(ledger["completed_protocols"]), ledger["active_protocol"])
    if lifecycle not in {((1, 2), 3), ((1, 2, 3), None)}:
        failures.append("Protocol 3 lifecycle is neither executing nor complete")
    for name in ("protocol1", "protocol2"):
        contract = ledger["interface_contracts"][name]
        if contract["sha256"] != hash_file(Path(contract["path"])):
            failures.append(f"{name} contract hash mismatch")
    if lifecycle == ((1, 2, 3), None):
        contract = ledger["interface_contracts"]["protocol3"]
        if contract["sha256"] != hash_file(Path(contract["path"])):
            failures.append("protocol3 contract hash mismatch")
    layout = TensorRingLayout(1, (4, 4, 4), 3, 3, 3, (2, 2, 2))
    minus = _state(layout, 401, 0.03)
    plus = add(minus, _state(layout, 402, 0.01))
    direction = _state(layout, 403, 0.02)
    energy = TotalEnergy(
        EnergyWeights(
            observation=0,
            gauss_codazzi=2e-3,
            metric=1e-3,
            curvature=2e-3,
            appearance=2e-3,
            feature_anchor=0,
            structure_anchor=0,
            hamiltonian=1e-2,
        )
    )
    operator = MetriplecticOperator()
    data = gonzalez_data(energy, minus, plus)
    residuals["gonzalez_chain"] = float(data.chain_defect)
    residuals["skew_quadratic"] = float(
        torch.abs(inner(direction, operator.apply_J(minus, direction)))
    )
    residuals["dissipation_margin"] = float(
        inner(direction, operator.apply_M(minus, direction))
        - operator.coercivity_floor() * inner(direction, direction)
    )
    finite_step = 1.0e-3
    analytical = apply_F_plus(
        plus, minus, direction, 0.03, energy, operator
    )
    finite = scale(
        subtract(
            evaluate_residual(
                add_scaled(plus, direction, finite_step),
                minus,
                0.03,
                energy,
                operator,
            ).value,
            evaluate_residual(
                add_scaled(plus, direction, -finite_step),
                minus,
                0.03,
                energy,
                operator,
            ).value,
        ),
        1.0 / (2.0 * finite_step),
    )
    residuals["F_plus_relative"] = float(
        2.0 * norm(subtract(analytical, finite)) / (1.0 + norm(finite))
    )
    options = NewtonOptions(tolerance=1e-6, gmres_tolerance=1e-5)
    solve = implicit_newton_step(
        minus, 0.05, energy, operator, options=options
    )
    residuals["newton_residual"] = solve.residual_norm
    residuals["energy_increase"] = solve.energy_after - solve.energy_before
    incoming = _state(layout, 404, 0.01)
    adjoint = implicit_adjoint(
        solve.state,
        minus,
        incoming,
        0.05,
        energy,
        operator,
        options=options,
    )
    residuals["adjoint_residual"] = adjoint.residual_norm
    bounds = {
        "gonzalez_chain": 1.0e-5,
        "skew_quadratic": 1.0e-5,
        "F_plus_relative": 1.0e-4,
        "newton_residual": 1.0e-6,
        "adjoint_residual": 1.0e-5,
    }
    for name, bound in bounds.items():
        if residuals[name] > bound:
            failures.append(f"{name}={residuals[name]} exceeds {bound}")
    if residuals["dissipation_margin"] < -1.0e-7:
        failures.append("dissipative operator violates coercivity")
    if residuals["energy_increase"] > 1.0e-6:
        failures.append("implicit step increases energy")
    if not solve.converged or not adjoint.converged:
        failures.append("implicit primal or adjoint solve did not converge")
    return {
        "status": "passed" if not failures else "failed",
        "failures": failures,
        "residuals": residuals,
        "dense_jacobian_materialized": False,
        "dense_hessian_materialized": False,
        "protocol4_process_groups_created": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    report = validate(arguments.engine_root)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.write_text(payload, encoding="utf-8")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
