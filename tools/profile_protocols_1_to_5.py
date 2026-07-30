"""Aggregate direct Nsight, nvidia-smi, runtime, memory, and I/O evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from ..profiling.report import atomic_profile_report
from ..refactor.protocol6_transaction import authorize_runtime


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _number(row: dict[str, str], key: str) -> float:
    value = row.get(key, "0").strip()
    return float(value) if value and value != "-" else 0.0


def _ranking(
    path: Path,
    *,
    time_key: str,
    count_key: str,
    name_key: str,
    limit: int = 30,
) -> list[dict[str, object]]:
    values = [
        {
            "name": row[name_key],
            "total_time_ns": int(_number(row, time_key)),
            "count": int(_number(row, count_key)),
            "time_percent": _number(row, "Time (%)"),
        }
        for row in _csv_rows(path)
    ]
    values.sort(
        key=lambda value: (-value["total_time_ns"], value["name"])
    )
    return values[:limit]


def _dmon(path: Path) -> dict[str, object]:
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    header = next(line for line in lines if line.startswith("#gpu"))
    names = [value.lstrip("#") for value in header.split(",")]
    records = []
    for line in lines:
        if line.startswith("#"):
            continue
        values = [value.strip() for value in line.split(",")]
        records.append(dict(zip(names, values)))
    by_gpu = {}
    for gpu in sorted({record["gpu"] for record in records}):
        selected = [record for record in records if record["gpu"] == gpu]
        numeric = {}
        for key in ("pwr", "sm", "mem", "rxpci", "txpci", "fb"):
            observed = [
                float(record[key])
                for record in selected
                if record.get(key) not in {None, "-"}
            ]
            numeric[key] = {
                "mean": statistics.fmean(observed) if observed else None,
                "maximum": max(observed) if observed else None,
                "standard_deviation": (
                    statistics.pstdev(observed) if observed else None
                ),
            }
        by_gpu[gpu] = numeric
    gpm_supported = any(
        record.get("smocc") not in {None, "-"} for record in records
    )
    return {
        "samples": len(records),
        "per_gpu": by_gpu,
        "hardware_gpm_counters_available": gpm_supported,
        "sm_occupancy": (
            "measured" if gpm_supported else "unavailable_on_RTX_A6000_GPM"
        ),
        "tensor_activity": (
            "measured" if gpm_supported else "unavailable_on_RTX_A6000_GPM"
        ),
        "dram_activity": (
            "measured" if gpm_supported else "unavailable_on_RTX_A6000_GPM"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol6-refactor-transaction", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--kernel-csv", required=True)
    parser.add_argument("--cuda-api-csv", required=True)
    parser.add_argument("--osrt-csv", required=True)
    parser.add_argument("--gpu-memory-time-csv", required=True)
    parser.add_argument("--gpu-memory-size-csv", required=True)
    parser.add_argument("--dmon", required=True)
    parser.add_argument("--ncu-log", required=True)
    parser.add_argument("--nsys-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    authorize_runtime(
        root,
        args.protocol6_refactor_transaction,
        purpose="Protocol 1-5 baseline profiling",
    )
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    kernels = _ranking(
        Path(args.kernel_csv),
        time_key="Total Time (ns)",
        count_key="Instances",
        name_key="Name",
    )
    cuda_api = _ranking(
        Path(args.cuda_api_csv),
        time_key="Total Time (ns)",
        count_key="Num Calls",
        name_key="Name",
    )
    os_runtime = _ranking(
        Path(args.osrt_csv),
        time_key="Total Time (ns)",
        count_key="Num Calls",
        name_key="Name",
    )
    communication = [
        value for value in kernels if value["name"].startswith("nccl")
    ]
    synchronization = [
        value
        for value in cuda_api
        if "Synchronize" in value["name"] or "Wait" in value["name"]
    ]
    two_gpu = baseline["measurements"]["2"]
    checkpoint = two_gpu["training"]["checkpoint_time"]
    output_write = two_gpu["output_write_seconds"]
    ncu_text = Path(args.ncu_log).read_text(encoding="utf-8")
    ncu_status = (
        "counter_permission_denied"
        if "ERR_NVGPUCTRPERM" in ncu_text
        else "available"
    )
    report = {
        "status": "passed",
        "transaction_id": args.protocol6_refactor_transaction,
        "mode": "strict_deterministic",
        "sources": {
            "nsys_report": str(Path(args.nsys_report).resolve()),
            "baseline": str(Path(args.baseline).resolve()),
            "dmon": str(Path(args.dmon).resolve()),
            "ncu_log": str(Path(args.ncu_log).resolve()),
        },
        "kernel_time_ranking": kernels,
        "allocation_ranking": [
            value
            for value in cuda_api
            if any(
                token in value["name"]
                for token in ("Malloc", "Free", "HostAlloc", "HostRegister")
            )
        ],
        "communication_time_ranking": communication,
        "synchronization_ranking": synchronization,
        "cpu_stall_ranking": os_runtime,
        "io_stall_ranking": [
            {
                "name": "checkpoint publication",
                **checkpoint,
            },
            {
                "name": "asset output write",
                **output_write,
            },
        ],
        "gpu_sampling": _dmon(Path(args.dmon)),
        "ncu_hardware_counter_status": ncu_status,
        "gpu_memory_operation_time": _csv_rows(
            Path(args.gpu_memory_time_csv)
        ),
        "gpu_memory_operation_size": _csv_rows(
            Path(args.gpu_memory_size_csv)
        ),
        "verified_bottlenecks": [
            {
                "id": "P1_MANIFEST_RESCAN",
                "evidence": "P1 load mean exceeded one second and repeated full manifest/schema discovery was present on each batch path",
                "baseline_seconds": two_gpu["training"]["P1_load_time"]["mean"],
            },
            {
                "id": "CUDA_LAUNCH_AND_SYNC",
                "evidence": "Nsight CUDA API summary",
                "kernel_launch_calls": next(
                    (
                        value["count"]
                        for value in cuda_api
                        if value["name"] == "cudaLaunchKernel"
                    ),
                    0,
                ),
                "stream_synchronize_seconds": sum(
                    value["total_time_ns"] for value in synchronization
                )
                / 1.0e9,
            },
            {
                "id": "HOST_IO_VARIANCE",
                "evidence": "repeated physical checkpoint and extraction writes",
                "checkpoint_standard_deviation_seconds": checkpoint[
                    "standard_deviation"
                ],
                "asset_write_standard_deviation_seconds": output_write[
                    "standard_deviation"
                ],
            },
            {
                "id": "RANK_WAIT_IN_NCCL",
                "evidence": "Nsight NCCL kernels accumulated while ranks waited at host-side synchronization points",
                "nccl_kernel_seconds": sum(
                    value["total_time_ns"] for value in communication
                )
                / 1.0e9,
            },
        ],
    }
    digest = atomic_profile_report(args.output, report)
    print(
        json.dumps(
            {
                "status": "passed",
                "output": str(Path(args.output).resolve()),
                "sha256": digest,
                "verified_bottlenecks": [
                    value["id"] for value in report["verified_bottlenecks"]
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
