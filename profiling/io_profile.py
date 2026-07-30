"""Linux file-read and CPU-stage timing records."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import statistics
import time


@dataclass(frozen=True)
class IORecord:
    path: str
    bytes_read: int
    samples_seconds: tuple[float, ...]
    mean_seconds: float
    standard_deviation_seconds: float
    bandwidth_bytes_per_second: float


def profile_pread(
    path: str | Path,
    *,
    block_bytes: int = 4 * 1024 * 1024,
    repeats: int = 3,
) -> IORecord:
    source = Path(path)
    if block_bytes <= 0 or repeats <= 0:
        raise ValueError("I/O profile sizes must be positive")
    file_size = source.stat().st_size
    values = []
    for _ in range(repeats):
        descriptor = os.open(source, os.O_RDONLY)
        try:
            start = time.perf_counter()
            offset = 0
            while offset < file_size:
                payload = os.pread(
                    descriptor, min(block_bytes, file_size - offset), offset
                )
                if not payload:
                    break
                offset += len(payload)
            values.append(time.perf_counter() - start)
        finally:
            os.close(descriptor)
    mean = statistics.fmean(values)
    return IORecord(
        str(source),
        file_size,
        tuple(values),
        mean,
        statistics.pstdev(values),
        file_size / max(mean, 1.0e-12),
    )
