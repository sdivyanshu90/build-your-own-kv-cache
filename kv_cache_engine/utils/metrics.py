"""Runtime metrics collection for the engine.

The :class:`MetricsCollector` is updated by the engine driver after
every scheduler step.  It keeps a small rolling window of recent
timings so the throughput / latency snapshots stay representative of
current load rather than the program's entire history.
"""

from __future__ import annotations

import logging
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Deque, Optional

if TYPE_CHECKING:  # pragma: no cover - import cycle avoidance
    from ..allocator import BlockAllocator
    from ..prefix_cache import PrefixCache
    from ..scheduler import Scheduler, SchedulerOutput

logger = logging.getLogger(__name__)


_DEFAULT_WINDOW = 100


@dataclass
class KVCacheMetrics:
    """Single immutable snapshot of engine state.

    All ``perc`` fields are in ``[0, 1]``; throughput is tokens/sec.
    """

    gpu_cache_usage_perc: float = 0.0
    cpu_cache_usage_perc: float = 0.0
    num_running_seqs: int = 0
    num_waiting_seqs: int = 0
    num_swapped_seqs: int = 0
    throughput_tokens_per_sec: float = 0.0
    avg_prompt_len: float = 0.0
    avg_output_len: float = 0.0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    prefix_cache_hit_rate: float = 0.0
    num_preemptions: int = 0
    num_swap_ins: int = 0
    num_swap_outs: int = 0
    num_cow_copies: int = 0


class MetricsCollector:
    """Accumulates per-step measurements and emits :class:`KVCacheMetrics`."""

    def __init__(
        self,
        scheduler: Optional["Scheduler"] = None,
        prefix_cache: Optional["PrefixCache"] = None,
        window: int = _DEFAULT_WINDOW,
    ) -> None:
        if window <= 0:
            raise ValueError(f"window must be positive, got {window}")
        self.scheduler = scheduler
        self.prefix_cache = prefix_cache
        self._step_times_ms: Deque[float] = deque(maxlen=window)
        self._tokens_per_step: Deque[int] = deque(maxlen=window)
        self._prompt_lens: Deque[int] = deque(maxlen=window)
        self._output_lens: Deque[int] = deque(maxlen=window)
        self._latencies_ms: Deque[float] = deque(maxlen=window)
        self.num_preemptions = 0
        self.num_swap_ins = 0
        self.num_swap_outs = 0
        self.num_cow_copies = 0

    # ------------------------------------------------------------------
    def record_step(
        self,
        scheduler_output: "SchedulerOutput",
        step_time_s: float,
    ) -> None:
        ms = step_time_s * 1000.0
        self._step_times_ms.append(ms)
        # One token is produced per running decode group per step.
        num_decode = scheduler_output.num_decode_groups
        num_prefill = scheduler_output.num_prefill_groups
        self._tokens_per_step.append(num_decode + num_prefill)
        self.num_swap_ins += len(scheduler_output.blocks_to_swap_in)
        self.num_swap_outs += len(scheduler_output.blocks_to_swap_out)
        self.num_cow_copies += sum(
            len(v) for v in scheduler_output.blocks_to_copy.values()
        )

    def record_request_finished(
        self,
        prompt_len: int,
        output_len: int,
        latency_ms: float,
    ) -> None:
        self._prompt_lens.append(prompt_len)
        self._output_lens.append(output_len)
        self._latencies_ms.append(latency_ms)

    def record_preemption(self) -> None:
        self.num_preemptions += 1

    # ------------------------------------------------------------------
    def get_metrics(self) -> KVCacheMetrics:
        sched = self.scheduler
        pc = self.prefix_cache
        gpu_alloc = sched.gpu_allocator if sched else None
        cpu_alloc = sched.cpu_allocator if sched else None

        gpu_used = (
            (gpu_alloc.num_total_blocks - gpu_alloc.get_num_free_blocks())
            / gpu_alloc.num_total_blocks
            if gpu_alloc and gpu_alloc.num_total_blocks
            else 0.0
        )
        cpu_used = (
            (cpu_alloc.num_total_blocks - cpu_alloc.get_num_free_blocks())
            / cpu_alloc.num_total_blocks
            if cpu_alloc and cpu_alloc.num_total_blocks
            else 0.0
        )
        return KVCacheMetrics(
            gpu_cache_usage_perc=gpu_used,
            cpu_cache_usage_perc=cpu_used,
            num_running_seqs=(
                sum(len(sg) for sg in sched.running) if sched else 0
            ),
            num_waiting_seqs=(
                sum(len(sg) for sg in sched.waiting) if sched else 0
            ),
            num_swapped_seqs=(
                sum(len(sg) for sg in sched.swapped) if sched else 0
            ),
            throughput_tokens_per_sec=self._throughput(),
            avg_prompt_len=_mean(self._prompt_lens),
            avg_output_len=_mean(self._output_lens),
            avg_latency_ms=_mean(self._latencies_ms),
            p50_latency_ms=_quantile(self._latencies_ms, 0.50),
            p95_latency_ms=_quantile(self._latencies_ms, 0.95),
            p99_latency_ms=_quantile(self._latencies_ms, 0.99),
            prefix_cache_hit_rate=pc.hit_rate if pc else 0.0,
            num_preemptions=self.num_preemptions,
            num_swap_ins=self.num_swap_ins,
            num_swap_outs=self.num_swap_outs,
            num_cow_copies=self.num_cow_copies,
        )

    # ------------------------------------------------------------------
    def _throughput(self) -> float:
        if not self._step_times_ms:
            return 0.0
        total_ms = sum(self._step_times_ms)
        total_tokens = sum(self._tokens_per_step)
        if total_ms <= 0:
            return 0.0
        return total_tokens / (total_ms / 1000.0)

    def log_metrics(self) -> None:
        m = self.get_metrics()
        logger.info(
            "metrics: gpu=%.2f%% cpu=%.2f%% running=%d waiting=%d "
            "swapped=%d tput=%.1ftok/s p95=%.1fms hit_rate=%.2f",
            m.gpu_cache_usage_perc * 100,
            m.cpu_cache_usage_perc * 100,
            m.num_running_seqs,
            m.num_waiting_seqs,
            m.num_swapped_seqs,
            m.throughput_tokens_per_sec,
            m.p95_latency_ms,
            m.prefix_cache_hit_rate,
        )


def _mean(values: Deque[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _quantile(values: Deque[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    sorted_vals = sorted(values)
    idx = int(round(q * (len(sorted_vals) - 1)))
    return float(sorted_vals[idx])
