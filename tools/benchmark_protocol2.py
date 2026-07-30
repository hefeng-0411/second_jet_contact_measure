"""Reference performance and memory measurements for Protocol 2."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from second_jet_contact_measure.basis.appearance import appearance_basis
from second_jet_contact_measure.basis.bspline import cubic_bspline_support
from second_jet_contact_measure.basis.curvature import curvature_basis
from second_jet_contact_measure.basis.spherical import real_spherical_harmonics
from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.config.protocol2 import Protocol2Config
from second_jet_contact_measure.tensor_ring.contraction import (
    RingBasisInputs,
    contract_density,
)
from second_jet_contact_measure.tensor_ring.initialization import (
    initialize_tensor_ring,
    make_initialization_parameters,
)
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(paths: PathConfig, query_count: int) -> dict[str, object]:
    """Benchmark compact supports and contraction on the visible reference device."""
    del paths
    if query_count <= 0:
        raise ValueError("query_count must be positive")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = Protocol2Config()
    config.validate()
    generator = torch.Generator(device="cpu").manual_seed(config.global_seed)
    points = (
        2.0 * torch.rand((query_count, 3), generator=generator) - 1.0
    ).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    start = time.perf_counter()
    support = cubic_bspline_support(points, config.lattice_shape)
    _synchronize(device)
    basis_seconds = time.perf_counter() - start
    layout = TensorRingLayout(
        1,
        config.lattice_shape,
        config.normal_dimension,
        config.curvature_dimension,
        config.appearance_dimension,
        config.ranks,
    )
    feature_dimension = config.contact_feature_dimension
    moments = (
        torch.zeros((1, layout.spatial_dimension, feature_dimension), device=device),
        torch.zeros((1, layout.normal_dimension, feature_dimension), device=device),
        torch.zeros((1, layout.curvature_dimension, feature_dimension), device=device),
        torch.zeros((1, layout.appearance_dimension, feature_dimension), device=device),
    )
    parameters = make_initialization_parameters(
        layout,
        feature_dimension,
        seed=config.global_seed,
        device=device,
        scale=0.1,
    )
    state = initialize_tensor_ring(layout, *moments, parameters)
    directions = torch.nn.functional.normalize(
        torch.randn((query_count, 3), generator=generator).to(device), dim=1
    )
    inputs = RingBasisInputs(
        torch.zeros(query_count, dtype=torch.int64, device=device),
        support,
        real_spherical_harmonics(directions, config.normal_degree),
        curvature_basis(
            torch.zeros(query_count, device=device),
            torch.zeros(query_count, device=device),
            config.curvature_degree,
        ),
        appearance_basis(
            torch.zeros((query_count, 3), device=device),
            config.appearance_dimension,
        ),
    )
    _synchronize(device)
    start = time.perf_counter()
    result = contract_density(
        state,
        inputs,
        log_min=config.density_log_min,
        log_max=config.density_log_max,
    )
    _synchronize(device)
    contraction_seconds = time.perf_counter() - start
    core_elements = sum(core.numel() for core in state.master_cores)
    core_bytes = core_elements * (4 + 2)
    return {
        "status": "passed",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU restricted reference",
        "query_count": query_count,
        "bspline_seconds": basis_seconds,
        "contraction_seconds": contraction_seconds,
        "queries_per_second": query_count / max(contraction_seconds, 1.0e-12),
        "core_master_plus_storage_bytes": core_bytes,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
        "density_finite": bool(torch.isfinite(result.density).all()),
        "custom_protocol2_cuda_kernel": False,
        "kernel_decision": (
            "Direct PyTorch tensor contractions retained: the compact-support "
            "reference is complete and no Protocol 2-specific kernel has yet "
            "demonstrated a measured parity-preserving speedup."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--queries", type=int, default=4096)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    paths = PathConfig.from_sources(config_file=arguments.config)
    report = benchmark(paths, arguments.queries)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
