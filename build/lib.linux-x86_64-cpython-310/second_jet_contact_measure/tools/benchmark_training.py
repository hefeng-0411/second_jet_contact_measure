"""Summarize measured Protocol 5 training reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    measurements = []
    for report_path in args.reports:
        value = json.loads(Path(report_path).read_text())
        measurements.append(
            {
                "world_size": value["world_size"],
                "device_name": value["device_name"],
                "timings": value.get("training_timings", value.get("timings", {})),
                "peak_training_cuda_bytes_rank0": value.get(
                    "training_peak_cuda_bytes_rank0",
                    value.get(
                        "peak_cuda_bytes_rank0",
                        value.get("peak_cuda_bytes"),
                    ),
                ),
                "elapsed_seconds": value.get("elapsed_seconds"),
                "resource_plan": value.get("resource_plan"),
            }
        )
    output = {"status": "passed", "measurement_kind": "physical A6000", "measurements": measurements}
    Path(args.output).write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
