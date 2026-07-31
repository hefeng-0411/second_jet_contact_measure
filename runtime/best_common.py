"""EMA terminal-state materialization shared by validation and extraction."""

from __future__ import annotations

from pathlib import Path

import torch

from ..energy.total import EnergyContext, EnergyWeights, TotalEnergy
from ..metriplectic.operator import MetriplecticOperator
from ..solver.newton import NewtonOptions
from ..training.batch_energy import BatchAdditiveEnergy
from ..training.forward_pipeline import execute_forward_pipeline
from .protocol5_engine import initialize_physical_batch


def resolve_checkpoint(run_root: str | Path, promotion: str) -> Path:
    candidate = Path(promotion)
    if candidate.is_dir() and (candidate / "manifest.json").is_file():
        return candidate
    from ..validation_async.promotion import PromotionManager

    return PromotionManager(Path(run_root) / "promotions").resolve(promotion)


def materialize_ema_terminal(payload: dict, *, device: torch.device | str):
    terminal = payload["terminal"]
    config = payload["config"]
    shadow = payload["ema"].get("shadow")
    if not shadow:
        raise ValueError("EMA parameters are required for evaluation and extraction")
    names = ("ux", "bx", "un", "bn", "ub", "bb", "ua", "ba")
    parameter_tensors = tuple(
        shadow[name].to(device, dtype=torch.float32).contiguous().requires_grad_(False)
        for name in names
    )
    initialization = initialize_physical_batch(
        tuple(terminal["uids"]),
        lattice_shape=tuple(config["lattice_shape"]),
        device=device,
        global_seed=int(config["seed"]),
        parameter_tensors=parameter_tensors,
    )
    energy = BatchAdditiveEnergy(
        TotalEnergy(
            EnergyWeights(
                observation=0,
                gauss_codazzi=1.0e-3,
                metric=1.0e-3,
                curvature=1.0e-3,
                appearance=1.0e-3,
                feature_anchor=0,
                structure_anchor=0,
                hamiltonian=1.0e-3,
            )
        )
    )
    operator = MetriplecticOperator()
    context = EnergyContext(pullback_metric=initialization.box_metric)
    options = NewtonOptions(
        tolerance=1.0e-6,
        max_iterations=6,
        gmres_tolerance=1.0e-7,
        gmres_restart=12,
        gmres_max_iterations=40,
    )
    solver_control = payload.get("solver_control", {})
    accepted_time_step = float(
        solver_control.get("last_accepted_time_step", config["time_step"])
    )
    forward = execute_forward_pipeline(
        lambda: initialization,
        lambda observations: observations.state,
        energy=energy,
        operator=operator,
        energy_context=context,
        time_steps=[accepted_time_step] * int(config["implicit_steps"]),
        options=options,
    )
    return initialization, forward
