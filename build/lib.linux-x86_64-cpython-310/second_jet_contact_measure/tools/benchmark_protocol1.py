"""Measure Protocol 1 stages that are executable on the current host."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.data.artifact_schema import discover_artifact_schema
from second_jet_contact_measure.data.bounding_box import parse_bounding_box
from second_jet_contact_measure.data.sparse_archives import (
    load_feature_archives,
    load_ss_archives,
)
from second_jet_contact_measure.data.uid_manifest import build_uid_manifest
from second_jet_contact_measure.diagnostics.environment_report import (
    collect_environment_report,
)
from second_jet_contact_measure.diagnostics.performance_report import (
    PerformanceReport,
    analytical_projections,
    measure,
)


def benchmark(paths: PathConfig) -> PerformanceReport:
    """Measure manifest, JSON, feature, and latent stages without invented GPU data."""
    timings = []
    schema, timing = measure(
        "artifact schema discovery",
        lambda: discover_artifact_schema(paths.dataset_root),
    )
    timings.append(timing)
    manifest, timing = measure("UID manifest construction", lambda: build_uid_manifest(schema))
    timings.append(timing)
    entry = manifest.entries[0]
    _, timing = measure("bounding-box JSON parsing", lambda: parse_bounding_box(entry.bounding_box))
    timings.append(timing)
    feature, timing = measure("features archive packing", lambda: load_feature_archives([entry.features]))
    timings.append(timing)
    ss, timing = measure("ss_latents archive packing", lambda: load_ss_archives([entry.ss_latents]))
    timings.append(timing)
    per_object_bytes = (
        feature.coordinates.numel() * feature.coordinates.element_size()
        + feature.values.numel() * feature.values.element_size()
        + ss.coordinates.numel() * ss.coordinates.element_size()
        + ss.values.numel() * ss.values.element_size()
    )
    environment = collect_environment_report()
    peak_cuda = tuple(
        int(__import__("torch").cuda.max_memory_allocated(index))
        for index in range(environment.cuda_device_count)
    )
    return PerformanceReport(
        environment.devices[0]["name"] if environment.devices else None,
        tuple(timings),
        None,
        peak_cuda,
        analytical_projections(per_object_bytes),
    )


def main() -> int:
    """Run available benchmarks and print or save measured JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    paths = PathConfig.from_sources(config_file=arguments.config)
    report = benchmark(paths).to_jsonable()
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
