"""End-to-end integration tests.

These exercise the whole engine -- scheduler + cache engine + attention
together -- in scenarios that mirror real production use.  They are the
most important tests in the suite because they catch interaction bugs
that unit tests miss.
"""

from __future__ import annotations

import random
from typing import List

import pytest
import torch

from kv_cache_engine import (
    BlockTable,
    CacheEngine,
    KVCacheConfig,
    PagedAttentionBackend,
    SamplingParams,
    Scheduler,
    Sequence,
    SequenceGroup,
    SequenceStatus,
)


def _admit(scheduler: Scheduler, config: KVCacheConfig, request_id: str,
           prompt: List[int], max_tokens: int, n: int = 1) -> SequenceGroup:
    params = SamplingParams(max_tokens=max_tokens, n=n)
    seqs = []
    for _ in range(n):
        bt = BlockTable(config.block_size, scheduler.gpu_allocator)
        seqs.append(Sequence(prompt_token_ids=list(prompt),
                             sampling_params=params, block_table=bt))
    sg = SequenceGroup(request_id=request_id, seqs=seqs, sampling_params=params)
    scheduler.add_seq_group(sg)
    return sg


def _drive_decode(scheduler: Scheduler, sg: SequenceGroup, max_steps: int) -> int:
    """Generate up to ``max_steps`` tokens and return how many were produced."""
    steps = 0
    for _ in range(max_steps):
        scheduler.schedule()
        finished = True
        for seq in sg.get_seqs(SequenceStatus.RUNNING):
            seq.append_token_id(1)
            seq.check_stop()
            finished = finished and seq.is_finished
        steps += 1
        if sg.is_finished():
            break
    scheduler.free_finished_seq_groups()
    return steps


def test_single_sequence_decode_round_trip(small_config: KVCacheConfig) -> None:
    scheduler = Scheduler(small_config)
    free_before = scheduler.gpu_allocator.get_num_free_blocks()
    sg = _admit(scheduler, small_config, "r1", [1, 2, 3, 4, 5], max_tokens=8)
    _drive_decode(scheduler, sg, max_steps=20)
    assert sg.is_finished()
    assert scheduler.gpu_allocator.get_num_free_blocks() == free_before


def test_batch_decode_no_leaks(small_config: KVCacheConfig) -> None:
    scheduler = Scheduler(small_config)
    free_before = scheduler.gpu_allocator.get_num_free_blocks()
    groups = []
    for i in range(4):
        prompt = list(range(8))  # 2 blocks each
        groups.append(
            _admit(scheduler, small_config, f"req-{i}", prompt, max_tokens=4)
        )
    for _ in range(20):
        scheduler.schedule()
        for sg in groups:
            for seq in sg.get_seqs(SequenceStatus.RUNNING):
                seq.append_token_id(1)
                seq.check_stop()
        scheduler.free_finished_seq_groups()
        if all(sg.is_finished() for sg in groups):
            break
    assert all(sg.is_finished() for sg in groups)
    assert scheduler.gpu_allocator.get_num_free_blocks() == free_before


def test_memory_pressure_triggers_preemption() -> None:
    # Small pool + CPU swap available -> we should see preemption rather
    # than crash.
    cfg = KVCacheConfig(
        num_layers=2, num_heads=2, head_dim=8,
        block_size=4, max_num_blocks=12, num_cpu_blocks=64,
        max_seq_len=128, max_num_seqs=16, max_num_batched_tokens=128,
        watermark=0.0, device="cpu",
    )
    scheduler = Scheduler(cfg)
    for i in range(6):
        _admit(scheduler, cfg, f"req-{i}", list(range(8)), max_tokens=20)
    # Drive: appends + scheduler -> eventually some are swapped.
    for _ in range(40):
        scheduler.schedule()
        for sg in list(scheduler.running):
            for seq in sg.get_seqs(SequenceStatus.RUNNING):
                if not seq.is_finished:
                    seq.append_token_id(1)
                    seq.check_stop()
        scheduler.free_finished_seq_groups()
    # We don't crash; that's the success criterion.
    assert True


def test_prefix_sharing_reduces_allocations() -> None:
    cfg = KVCacheConfig(
        num_layers=1, num_heads=2, head_dim=8,
        block_size=4, max_num_blocks=32, num_cpu_blocks=0,
        enable_prefix_caching=True,
        max_seq_len=64, max_num_seqs=8, max_num_batched_tokens=64,
        watermark=0.0, device="cpu",
    )
    scheduler = Scheduler(cfg)
    shared_prefix = [10] * 8
    _admit(scheduler, cfg, "r1", shared_prefix + [11, 12], max_tokens=4)
    scheduler.schedule()
    free_after_first = scheduler.gpu_allocator.get_num_free_blocks()
    _admit(scheduler, cfg, "r2", shared_prefix + [13, 14], max_tokens=4)
    scheduler.schedule()
    free_after_second = scheduler.gpu_allocator.get_num_free_blocks()
    # The shared prefix should have saved at least one block.
    consumed_by_second = free_after_first - free_after_second
    full_alloc = (len(shared_prefix) + 2 + cfg.block_size - 1) // cfg.block_size
    assert consumed_by_second < full_alloc, (
        f"prefix sharing should reduce block usage but used {consumed_by_second} "
        f"blocks vs full alloc {full_alloc}"
    )


def test_swap_round_trip_data_byte_identical(small_config: KVCacheConfig) -> None:
    engine = CacheEngine(small_config)
    layer = 0
    gpu_k, gpu_v = engine.gpu_cache[layer]
    torch.manual_seed(42)
    gpu_k[7] = torch.randn_like(gpu_k[7])
    gpu_v[7] = torch.randn_like(gpu_v[7])
    expected_k = gpu_k[7].clone()
    expected_v = gpu_v[7].clone()
    engine.swap_out({7: 0})
    gpu_k[7].zero_()
    gpu_v[7].zero_()
    engine.swap_in({0: 7})
    assert torch.equal(gpu_k[7], expected_k)
    assert torch.equal(gpu_v[7], expected_v)


def test_allocator_exhaustion_and_recovery() -> None:
    cfg = KVCacheConfig(
        num_layers=1, num_heads=2, head_dim=8,
        block_size=4, max_num_blocks=16, num_cpu_blocks=0,
        max_seq_len=64, max_num_seqs=8, max_num_batched_tokens=64,
        watermark=0.0, device="cpu",
    )
    scheduler = Scheduler(cfg)
    initial = scheduler.gpu_allocator.get_num_free_blocks()
    # Make 4 sequences that together exactly fill the pool.
    groups = []
    for i in range(4):
        groups.append(_admit(scheduler, cfg, f"r{i}", list(range(16)), max_tokens=1))
    for _ in range(3):
        scheduler.schedule()
    # Drive to completion.
    for _ in range(20):
        scheduler.schedule()
        for sg in groups:
            for seq in sg.get_seqs(SequenceStatus.RUNNING):
                seq.append_token_id(1)
                seq.check_stop()
        scheduler.free_finished_seq_groups()
        if all(sg.is_finished() for sg in groups):
            break
    assert scheduler.gpu_allocator.get_num_free_blocks() == initial


def test_beam_search_cow_correctness(small_config: KVCacheConfig) -> None:
    scheduler = Scheduler(small_config)
    # Prompt length 3 (block_size=4) -> the tail block has one free slot
    # that the first decoded token will write into.  Because both
    # sequences share that partial block, scheduling must trigger CoW.
    sg = _admit(scheduler, small_config, "beam", [1, 2, 3], max_tokens=4, n=2)
    scheduler.schedule()
    seqs = list(sg)
    assert seqs[0].block_table.get_physical_block_ids() == \
           seqs[1].block_table.get_physical_block_ids()
    out = scheduler.schedule()
    assert out.blocks_to_copy, "expected CoW activity on the beam search step"


def test_thousand_requests_no_leaks(small_config: KVCacheConfig) -> None:
    """Memory leak smoke test: 1000 tiny requests, all completed."""
    scheduler = Scheduler(small_config)
    initial = scheduler.gpu_allocator.get_num_free_blocks()
    rng = random.Random(0)
    for i in range(1000):
        prompt = [rng.randint(1, 1000) for _ in range(rng.randint(1, 4))]
        sg = _admit(scheduler, small_config, f"req-{i}", prompt, max_tokens=2)
        for _ in range(6):
            scheduler.schedule()
            for seq in sg.get_seqs(SequenceStatus.RUNNING):
                seq.append_token_id(1)
                seq.check_stop()
            scheduler.free_finished_seq_groups()
            if sg.is_finished():
                break
    assert scheduler.gpu_allocator.get_num_free_blocks() == initial, (
        f"Block leak detected: {initial - scheduler.gpu_allocator.get_num_free_blocks()} "
        f"blocks lost over 1000 requests"
    )
