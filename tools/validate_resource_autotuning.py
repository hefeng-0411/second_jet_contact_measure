"""Validate that automatic resource choices execute real batched work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--training", required=True)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    training = json.loads(Path(args.training).read_text())
    evaluation = json.loads(Path(args.evaluation).read_text())
    selected = plan["resource_plan"]
    if plan.get("status") != "passed" or not selected["enabled"]:
        raise RuntimeError("collective resource plan is unavailable")
    if training.get("status") != "passed" or training["batch_size"] <= 1:
        raise RuntimeError("automatic training did not execute a real larger batch")
    if not training["resource_plan"]["enabled"]:
        raise RuntimeError("training report did not retain its automatic resource plan")
    for manifold in ("eval_70", "eval_90"):
        report = evaluation[manifold]
        if report["used_view_microbatch"] <= 1:
            raise RuntimeError("evaluation views were not physically microbatched")
        if report["resource_plan"] is None:
            raise RuntimeError("evaluation report omitted the resource plan")
    report = {
        "status": "passed",
        "selected_devices": selected["visible_devices"],
        "collective_minimum_free_bytes": selected["minimum_free_bytes"],
        "planned_training_batch_size": selected["training_batch_size"],
        "executed_training_batch_size": training["batch_size"],
        "planned_view_microbatch": selected["evaluation_view_microbatch"],
        "executed_evaluation_view_microbatch": evaluation["eval_70"][
            "used_view_microbatch"
        ],
        "planned_extraction_spatial_tile": selected["extraction_spatial_tile"],
        "allow_tf32": selected["allow_tf32"],
        "numerical_policy": selected["numerical_policy"],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
