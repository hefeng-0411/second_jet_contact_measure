"""torchrun entrypoint for 2–4 GPU A6000/A100 execution."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from ..config.protocol4 import Protocol4Config
from ..refactor.protocol6_transaction import authorize_runtime
from .distributed_engine import DistributedEngine
from .evaluate import evaluate
from .checkpoint import load_checkpoint, save_checkpoint
from .train_or_infer import execute_step, make_state


def load_config(path: str | Path) -> Protocol4Config:
    data = json.loads(Path(path).read_text())
    allowed = set(Protocol4Config.__dataclass_fields__)
    return Protocol4Config(**{key: value for key, value in data.items() if key in allowed})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("validate", "train", "infer", "evaluate"), default="validate")
    parser.add_argument("--resume")
    parser.add_argument("--checkpoint-output")
    parser.add_argument("--protocol6-refactor-transaction")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    authorize_runtime(
        root,
        args.protocol6_refactor_transaction,
        purpose="legacy distributed production entrypoint",
        production=True,
    )
    config = load_config(args.config)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    if dist.get_world_size() != config.world_size:
        raise RuntimeError("torchrun world size does not match launch configuration")
    engine = DistributedEngine.create(config, batch=config.batch_size, padded_rank=16, device=f"cuda:{local_rank}")
    gx, global_cores = make_state(engine)
    if args.resume:
        gx, global_cores, _ = load_checkpoint(
            args.resume, engine.mesh, engine.spatial, device=f"cuda:{local_rank}"
        )
    metrics = (
        evaluate(engine)
        if args.mode == "evaluate"
        else execute_step(engine, gx, global_cores)
    )
    if args.checkpoint_output:
        contract_hashes = {}
        import hashlib
        for number in range(1, 5):
            path = root / "contracts" / f"protocol{number}_contract.json"
            contract_hashes[str(number)] = hashlib.sha256(path.read_bytes()).hexdigest()
        save_checkpoint(
            args.checkpoint_output,
            gx,
            global_cores,
            engine.mesh,
            engine.spatial,
            {
                "protocol1_schema_chart": "protocol1_contract",
                "protocol2_basis_tensor_ring": "protocol2_contract",
                "protocol3_solver": "protocol3_contract",
                "protocol4_process_mesh": {
                    "world_size": config.world_size,
                    "spatial_size": config.spatial_size,
                    "view_size": config.view_size,
                },
                "execution_ledger_hash": hashlib.sha256(
                    (root / "EXECUTION_STATE.json").read_bytes()
                ).hexdigest(),
                "contract_hashes": contract_hashes,
                "optimizer_state": None,
            },
        )
    if dist.get_rank() == 0:
        print(json.dumps(metrics, sort_keys=True))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
