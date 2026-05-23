"""Lightweight context-manager based profiler.

Production deployments would wire this up to NVTX ranges so timings show
up in Nsight Systems traces; the bare-minimum implementation here is
sufficient for tests and the benchmark script.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections import defaultdict
from typing import Dict, Iterator, List

logger = logging.getLogger(__name__)


class Profiler:
    """Records per-section wall times.

    The same section name may be entered multiple times; the recorded
    durations are accumulated separately so callers can compute mean /
    p95 / total per name.
    """

    def __init__(self) -> None:
        self._records: Dict[str, List[float]] = defaultdict(list)

    @contextlib.contextmanager
    def section(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._records[name].append(elapsed_ms)

    def reset(self) -> None:
        self._records.clear()

    def summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for name, samples in self._records.items():
            if not samples:
                continue
            sorted_samples = sorted(samples)
            out[name] = {
                "count": float(len(samples)),
                "total_ms": float(sum(samples)),
                "mean_ms": float(sum(samples) / len(samples)),
                "min_ms": float(sorted_samples[0]),
                "max_ms": float(sorted_samples[-1]),
                "p50_ms": float(sorted_samples[len(sorted_samples) // 2]),
                "p95_ms": float(
                    sorted_samples[max(0, int(0.95 * (len(sorted_samples) - 1)))]
                ),
            }
        return out

    def log_summary(self) -> None:
        for name, stats in sorted(self.summary().items()):
            logger.info(
                "[profile] %-32s count=%d total=%.2fms mean=%.2fms p95=%.2fms",
                name,
                int(stats["count"]),
                stats["total_ms"],
                stats["mean_ms"],
                stats["p95_ms"],
            )


_GLOBAL_PROFILER = Profiler()


@contextlib.contextmanager
def profile_section(name: str) -> Iterator[None]:
    """Module-level helper that uses a process-wide profiler."""
    with _GLOBAL_PROFILER.section(name):
        yield


def get_global_profiler() -> Profiler:
    return _GLOBAL_PROFILER
