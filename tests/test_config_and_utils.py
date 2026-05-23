"""Tests for config validation, metrics, and the profiler.

These are tiny components but they sit in the hot path of every
production driver script.  We exercise validation failures, throughput
arithmetic, and the profiler's quantile reports so they don't silently
regress.
"""

from __future__ import annotations

import time

import pytest
import torch

from kv_cache_engine import (
    KVCacheConfig,
    KVCacheConfigError,
    MetricsCollector,
    PrefixCache,
    Profiler,
    Scheduler,
    SchedulerOutput,
)
from kv_cache_engine.utils.profiler import get_global_profiler, profile_section


# ---------------------------------------------------------------------------
# KVCacheConfig validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("num_layers", 0),
        ("num_heads", 0),
        ("head_dim", -1),
        ("block_size", 7),  # not in supported set
        ("max_num_blocks", 0),
        ("num_cpu_blocks", -1),
        ("gpu_memory_utilization", 0.0),
        ("gpu_memory_utilization", 1.5),
        ("max_seq_len", 0),
        ("max_num_seqs", 0),
        ("max_num_batched_tokens", 0),
        ("watermark", 1.0),
        ("watermark", -0.1),
    ],
)
def test_config_rejects_bad_values(field: str, value) -> None:
    kwargs = dict(num_layers=2, num_heads=2, head_dim=8)
    kwargs[field] = value
    with pytest.raises(KVCacheConfigError):
        KVCacheConfig(**kwargs)


def test_config_dtype_unsupported_raises() -> None:
    with pytest.raises(KVCacheConfigError):
        KVCacheConfig(
            num_layers=2, num_heads=2, head_dim=8,
            dtype=torch.complex64,  # unsupported
        )


def test_bytes_per_token_formula() -> None:
    cfg = KVCacheConfig(
        num_layers=4, num_heads=8, head_dim=64,
        block_size=16, dtype=torch.float16,
    )
    # 2 * 4 * 8 * 64 * 2 bytes = 8192
    assert cfg.bytes_per_token() == 2 * 4 * 8 * 64 * 2


def test_bytes_per_block_is_block_size_times_bytes_per_token() -> None:
    cfg = KVCacheConfig(num_layers=2, num_heads=2, head_dim=8, block_size=16)
    assert cfg.bytes_per_block() == cfg.block_size * cfg.bytes_per_token()


def test_int8_includes_scale_overhead() -> None:
    cfg = KVCacheConfig(
        num_layers=2, num_heads=2, head_dim=16,
        block_size=16, dtype=torch.int8,
    )
    # base = 1 byte; scale_dtype = fp16 (2 bytes) amortised over 16 slots
    expected = 1 + 2 / 16
    assert cfg.bytes_per_element_with_scale() == pytest.approx(expected)


def test_max_blocks_per_seq_ceils() -> None:
    cfg = KVCacheConfig(
        num_layers=1, num_heads=1, head_dim=8,
        block_size=16, max_seq_len=130,
    )
    # ceil(130 / 16) = 9
    assert cfg.max_blocks_per_seq() == 9


def test_derive_num_cpu_blocks_for_zero_swap() -> None:
    cfg = KVCacheConfig(
        num_layers=1, num_heads=1, head_dim=8,
        block_size=16, swap_space_gb=0.0,
    )
    assert cfg.derive_num_cpu_blocks() == 0


# ---------------------------------------------------------------------------
# MetricsCollector
# ---------------------------------------------------------------------------


def test_metrics_collector_throughput(small_config: KVCacheConfig) -> None:
    scheduler = Scheduler(small_config)
    pc = PrefixCache(block_size=small_config.block_size)
    mc = MetricsCollector(scheduler=scheduler, prefix_cache=pc)
    fake = SchedulerOutput()
    fake.num_prefill_groups = 1
    fake.num_decode_groups = 3
    mc.record_step(fake, step_time_s=0.001)
    mc.record_step(fake, step_time_s=0.001)
    m = mc.get_metrics()
    # Two steps, each contributed 4 tokens, total time 0.002s -> 4000 tok/s
    assert m.throughput_tokens_per_sec == pytest.approx(4000.0)


def test_metrics_records_finish_and_quantiles(small_config: KVCacheConfig) -> None:
    scheduler = Scheduler(small_config)
    mc = MetricsCollector(scheduler=scheduler)
    for ms in [10.0, 20.0, 30.0, 40.0, 50.0]:
        mc.record_request_finished(prompt_len=10, output_len=5, latency_ms=ms)
    m = mc.get_metrics()
    assert m.avg_latency_ms == pytest.approx(30.0)
    assert m.p50_latency_ms == pytest.approx(30.0)
    assert m.p95_latency_ms == pytest.approx(50.0)


def test_metrics_increments_counters(small_config: KVCacheConfig) -> None:
    scheduler = Scheduler(small_config)
    mc = MetricsCollector(scheduler=scheduler)
    out = SchedulerOutput(
        blocks_to_swap_in={0: 1, 2: 3},
        blocks_to_swap_out={5: 6},
        blocks_to_copy={7: [8, 9]},
    )
    mc.record_step(out, step_time_s=0.001)
    mc.record_preemption()
    metrics = mc.get_metrics()
    assert metrics.num_swap_ins == 2
    assert metrics.num_swap_outs == 1
    assert metrics.num_cow_copies == 2
    assert metrics.num_preemptions == 1


def test_metrics_with_no_scheduler() -> None:
    mc = MetricsCollector(scheduler=None)
    metrics = mc.get_metrics()
    assert metrics.gpu_cache_usage_perc == 0.0
    assert metrics.num_running_seqs == 0


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------


def test_profiler_records_samples() -> None:
    prof = Profiler()
    with prof.section("alpha"):
        time.sleep(0.001)
    with prof.section("alpha"):
        time.sleep(0.001)
    with prof.section("beta"):
        time.sleep(0.001)
    summary = prof.summary()
    assert summary["alpha"]["count"] == 2
    assert summary["beta"]["count"] == 1
    assert summary["alpha"]["total_ms"] > 0
    assert summary["alpha"]["mean_ms"] > 0


def test_profiler_reset() -> None:
    prof = Profiler()
    with prof.section("x"):
        pass
    assert prof.summary()
    prof.reset()
    assert prof.summary() == {}


def test_global_profiler_helper() -> None:
    prof = get_global_profiler()
    prof.reset()
    with profile_section("global-test"):
        time.sleep(0.001)
    assert "global-test" in prof.summary()


# ---------------------------------------------------------------------------
# PrefixCache extras
# ---------------------------------------------------------------------------


def test_prefix_cache_acquire_release() -> None:
    pc = PrefixCache(block_size=4)
    pc.insert([1, 2, 3, 4], [10])
    pc.acquire([1, 2, 3, 4])
    # eviction should now be blocked.
    assert pc.evict_lru(1) == []
    pc.release([1, 2, 3, 4])
    assert pc.evict_lru(1) == [10]


def test_prefix_cache_disabled_paths_are_safe() -> None:
    pc = PrefixCache(block_size=4, enabled=False)
    pc.insert([1, 2, 3, 4], [10])  # no-op
    pc.acquire([1, 2, 3, 4])
    pc.release([1, 2, 3, 4])
    assert pc.evict_lru(1) == []
    assert pc.match_prefix([1, 2, 3, 4]) == (0, [])
    assert pc.get_cached_block_ids([1, 2, 3, 4]) == []


def test_prefix_cache_reset_stats() -> None:
    pc = PrefixCache(block_size=4)
    pc.insert([1, 2, 3, 4], [10])
    pc.match_prefix([1, 2, 3, 4])
    pc.reset_stats()
    assert pc.num_lookups == 0
    assert pc.hit_rate == 0.0
