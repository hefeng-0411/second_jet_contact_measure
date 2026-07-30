"""Protocol 5 distributed training entrypoint."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from ..config.protocol5 import load_protocol5_config
from ..orchestration.batch_state import BatchDescriptor
from ..orchestration.batch_state import deterministic_batch_manifest
from .protocol5_engine import Protocol5Engine, write_training_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--uid")
    parser.add_argument("--checkpoint-root")
    parser.add_argument("--report")
    parser.add_argument("--disable-memory-autotune", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-batch-size", type=int)
    parser.add_argument("--memory-target-fraction", type=float)
    parser.add_argument("--memory-reserve-gib", type=float)
    parser.add_argument("--protocol6-refactor-transaction")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = load_protocol5_config(args.config)
    overrides = {}
    if args.disable_memory_autotune:
        overrides["auto_tune_memory"] = False
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.max_batch_size is not None:
        overrides["max_batch_size"] = args.max_batch_size
    if args.memory_target_fraction is not None:
        overrides["memory_target_fraction"] = args.memory_target_fraction
    if args.memory_reserve_gib is not None:
        overrides["memory_reserve_gib"] = args.memory_reserve_gib
    if overrides:
        config = replace(config, **overrides)
        config.validate()
    engine = Protocol5Engine.create(
        root,
        config,
        protocol6_transaction_id=args.protocol6_refactor_transaction,
    )
    from ..config.paths import PathConfig
    from ..data.artifact_schema import discover_artifact_schema
    from ..data.uid_manifest import build_uid_manifest

    schema = discover_artifact_schema(PathConfig.from_sources().dataset_root)
    manifest = build_uid_manifest(schema)
    ordered_uids = tuple(item.uid for item in manifest.entries)
    digest = hashlib.sha256()
    digest.update(str(schema.dataset_physical_root).encode())
    for manifest_uid in ordered_uids:
        digest.update(manifest_uid.encode())
    schema_hash = digest.hexdigest()
    if args.uid is None:
        descriptor = deterministic_batch_manifest(
            ordered_uids,
            epochs=1,
            batch_size=engine.config.batch_size,
            global_seed=505,
            dataset_schema_hash=schema_hash,
            contract_hashes=engine.machine.contract_hashes,
        )[0]
    else:
        descriptor = BatchDescriptor(
            0,
            0,
            (args.uid,),
            torch.arange(24, dtype=torch.int64)[None],
            schema_hash,
            engine.machine.contract_hashes,
            505,
        )
    output = engine.train_step(
        descriptor,
        checkpoint_root=args.checkpoint_root or config.checkpoint_root,
    )
    engine.complete(
        output.optimizer_result.optimizer_step,
        1,
        1,
    )
    if engine.context.global_rank_zero:
        report = (
            Path(args.report)
            if args.report
            else root / "diagnostics" / f"protocol5_training_{config.world_size}gpu.json"
        )
        write_training_report(
            report,
            output,
            world_size=config.world_size,
            device_name=torch.cuda.get_device_name(engine.context.device),
            resource_plan=engine.resource_plan,
        )
        print(json.dumps({"status": "passed", "checkpoint": str(output.checkpoint)}))
    engine.close()


if __name__ == "__main__":
    main()
