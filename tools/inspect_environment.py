"""Print the immutable Protocol 1 environment and topology report."""

from __future__ import annotations

import json

from second_jet_contact_measure.diagnostics.environment_report import (
    collect_environment_report,
)
from second_jet_contact_measure.diagnostics.gpu_topology_report import (
    collect_gpu_topology,
)


def main() -> int:
    """Collect and print environment diagnostics as deterministic JSON."""
    report = {
        "environment": collect_environment_report().to_jsonable(),
        "gpu_topology": collect_gpu_topology().to_jsonable(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
