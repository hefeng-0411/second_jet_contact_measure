"""Operational compatibility checks for the numerical runtime."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path


@dataclass(frozen=True)
class RuntimeCompatibility:
    root: Path
    required_paths: tuple[str, ...]
    imported_modules: tuple[str, ...]


def verify_runtime_compatibility(root: str | Path) -> RuntimeCompatibility:
    project = Path(root).resolve()
    relative_paths = (
        "data/manifold_loader.py",
        "tensor_ring/initialization.py",
        "solver/implicit_step.py",
        "training/step_commit.py",
    )
    missing = [name for name in relative_paths if not (project / name).is_file()]
    if missing:
        raise FileNotFoundError(f"required runtime files are missing: {missing}")
    modules = (
        "second_jet_contact_measure.data.manifold_loader",
        "second_jet_contact_measure.tensor_ring.initialization",
        "second_jet_contact_measure.solver.implicit_step",
        "second_jet_contact_measure.training.step_commit",
    )
    for module in modules:
        importlib.import_module(module)
    return RuntimeCompatibility(project, relative_paths, modules)
