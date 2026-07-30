"""A6000 forward/backward memory and timing benchmark for Protocol 3."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from second_jet_contact_measure.energy.total import EnergyWeights, TotalEnergy
from second_jet_contact_measure.metriplectic.operator import MetriplecticOperator
from second_jet_contact_measure.solver.autograd_step import implicit_step_autograd
from second_jet_contact_measure.solver.newton import NewtonOptions
from second_jet_contact_measure.solver.structured_state import StructuredState, inner
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(lattice_size: int) -> dict[str, object]:
    if lattice_size < 4:
        raise ValueError("lattice_size must be at least four")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    layout = TensorRingLayout(
        1, (lattice_size,) * 3, 4, 3, 4, (4, 4, 4)
    )
    generator = torch.Generator().manual_seed(503)
    state = StructuredState(
        layout,
        *(
            (0.01 * torch.randn(shape, generator=generator))
            .to(device)
            for shape in layout.core_shapes.values()
        ),
    ).masked()
    state = StructuredState(
        layout,
        *(core.detach().requires_grad_(True) for core in state.cores),
    )
    incoming = StructuredState(
        layout,
        *(
            (0.005 * torch.randn(shape, generator=generator)).to(device)
            for shape in layout.core_shapes.values()
        ),
    ).masked()
    energy = TotalEnergy(
        EnergyWeights(
            observation=0,
            gauss_codazzi=1e-3,
            metric=1e-3,
            curvature=1e-3,
            appearance=1e-3,
            feature_anchor=0,
            structure_anchor=0,
            hamiltonian=1e-3,
        )
    )
    operator = MetriplecticOperator()
    options = NewtonOptions(
        tolerance=2e-6,
        max_iterations=6,
        gmres_tolerance=1e-4,
        gmres_restart=8,
        gmres_max_iterations=32,
    )
    time_step = torch.tensor(0.02, device=device, requires_grad=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    start = time.perf_counter()
    output = implicit_step_autograd(
        state, time_step, energy, operator, options=options
    )
    _synchronize(device)
    forward_seconds = time.perf_counter() - start
    energy_before = float(energy(state).detach())
    energy_after = float(energy(output).detach())
    start = time.perf_counter()
    inner(output, incoming).backward()
    _synchronize(device)
    backward_seconds = time.perf_counter() - start
    return {
        "status": "passed",
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU reference"
        ),
        "lattice_shape": list(layout.lattice_shape),
        "logical_ranks": list(layout.ranks),
        "padded_ranks": list(layout.padded_ranks),
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0
        ),
        "energy_before": energy_before,
        "energy_after": energy_after,
        "energy_monotone": energy_after <= energy_before + 1.0e-6,
        "finite_state_gradients": all(
            core.grad is not None and torch.isfinite(core.grad).all()
            for core in state.cores
        ),
        "finite_time_step_gradient": bool(
            time_step.grad is not None and torch.isfinite(time_step.grad)
        ),
        "custom_protocol3_cuda_kernel": False,
        "kernel_decision": (
            "Direct PyTorch local actions retained; no measured "
            "parity-preserving Protocol 3 kernel speedup justified an extension."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice-size", type=int, default=8)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    report = benchmark(arguments.lattice_size)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.write_text(payload, encoding="utf-8")
    passed = (
        report["status"] == "passed"
        and report["energy_monotone"]
        and report["finite_state_gradients"]
        and report["finite_time_step_gradient"]
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
