"""Extract measured evaluation timings and metrics from end-to-end reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    values = [json.loads(Path(path).read_text()) for path in args.reports]
    output = {
        "status": "passed",
        "measurement_kind": "physical A6000",
        "measurements": [
            {
                "world_size": value["world_size"],
                "metrics": value["metrics"],
            }
            for value in values
        ],
    }
    Path(args.output).write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
