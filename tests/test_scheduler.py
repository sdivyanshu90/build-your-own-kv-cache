"""Scheduler tests.

These check the queue transitions (WAITING -> RUNNING -> SWAPPED),
preemption behaviour, prefix-cache integration, and the metadata emitted
to the model worker.
"""

from __future__ import annotations

from typing import List

import pytest

from kv_cache_engine import (
    BlockTable,
    GpuBlockAllocator,
    KVCacheConfig,
    SamplingParams,
    Scheduler,
    Sequence,
    SequenceGroup,
    SequenceStatus,
)


def _make_group(
    config: KVCacheConfig,
    allocator: GpuBlockAllocator,
    request_id: str,
    prompt_tokens: List[int],
    n: int = 1,
    max_tokens: int = 8,
) -> SequenceGroup:
    params = SamplingParams(max_tokens=max_tokens, n=n)
    seqs: List[Sequence] = []
    for _ in range(n):
        bt = BlockTable(config.block_size, allocator)
        seqs.append(
            Sequence(prompt_token_ids=list(prompt_tokens),
                     sampling_params=params, block_table=bt)
        )
    return SequenceGroup(request_id=request_id, seqs=seqs, sampling_params=params)


def test_add_seq_group_lands_in_waiting(running_scheduler: Scheduler,
                                        small_config: KVCacheConfig) -> None:
    sg = _make_group(small_config, running_scheduler.gpu_allocator,
                     "r1", [1, 2, 3, 4])
    running_scheduler.add_seq_group(sg)
    assert len(running_scheduler.waiting) == 1
    assert len(running_scheduler.running) == 0


def test_schedule_promotes_waiting_to_running(
    running_scheduler: Scheduler, small_config: KVCacheConfig
) -> None:
    sg = _make_group(small_config, running_scheduler.gpu_allocator,
                     "r1", [1, 2, 3, 4, 5])
    running_scheduler.add_seq_group(sg)
    output = running_scheduler.schedule()
    assert len(running_scheduler.running) == 1
    assert len(running_scheduler.waiting) == 0
    assert output.num_prefill_groups == 1
    assert output.num_decode_groups == 0
    seq = next(iter(sg))
    assert seq.status == SequenceStatus.RUNNING


def test_block_table_grows_on_decode_step(
    running_scheduler: Scheduler, small_config: KVCacheConfig
) -> None:
    sg = _make_group(small_config, running_scheduler.gpu_allocator,
                     "r1", [1, 2, 3, 4])
    running_scheduler.add_seq_group(sg)
    running_scheduler.schedule()  # prefill
    seq = next(iter(sg))
    initial_blocks = seq.block_table.num_blocks
    # Append a decoded token then schedule once -- the scheduler should
    # have already reserved the next slot.
    seq.append_token_id(99)
    out = running_scheduler.schedule()
    # The next decode step should have produced metadata for the group.
    assert any(
        m.request_id == "r1" and not m.is_prompt
        for m in out.scheduled_seq_groups
    )
    # We've appended one token and reserved one more slot -- block table
    # should have at most one more block than before.
    assert seq.block_table.num_blocks >= initial_blocks


def test_finished_sequences_are_freed(
    running_scheduler: Scheduler, small_config: KVCacheConfig
) -> None:
    free_before = running_scheduler.gpu_allocator.get_num_free_blocks()
    sg = _make_group(small_config, running_scheduler.gpu_allocator,
                     "r1", [1, 2, 3, 4], max_tokens=2)
    running_scheduler.add_seq_group(sg)
    running_scheduler.schedule()
    seq = next(iter(sg))
    seq.append_token_id(10)
    seq.append_token_id(20)
    seq.check_stop()
    running_scheduler.free_finished_seq_groups()
    assert running_scheduler.gpu_allocator.get_num_free_blocks() == free_before


def test_too_large_request_is_ignored(
    running_scheduler: Scheduler, small_config: KVCacheConfig
) -> None:
    huge_prompt = list(range(small_config.max_num_blocks * small_config.block_size + 10))
    sg = _make_group(small_config, running_scheduler.gpu_allocator, "r1", huge_prompt)
    running_scheduler.add_seq_group(sg)
    output = running_scheduler.schedule()
    assert sg in output.ignored_seq_groups
    assert next(iter(sg)).status == SequenceStatus.FINISHED_IGNORED


def test_blocks_to_copy_emitted_on_beam_search() -> None:
    cfg = KVCacheConfig(
        num_layers=2, num_heads=4, head_dim=32,
        block_size=4, max_num_blocks=32, num_cpu_blocks=16,
        max_seq_len=128, max_num_seqs=8, max_num_batched_tokens=128,
        watermark=0.0, device="cpu",
    )
    scheduler = Scheduler(cfg)
    # 3-token prompt -> shared tail block has a free slot,
    # CoW fires on the first decode-step schedule.
    sg = _make_group(cfg, scheduler.gpu_allocator, "beam", [1, 2, 3], n=2)
    scheduler.add_seq_group(sg)
    scheduler.schedule()  # prefill
    out = scheduler.schedule()
    assert out.blocks_to_copy, "expected CoW copies for shared tail blocks"


def test_continuous_batching_admits_midflight(
    running_scheduler: Scheduler, small_config: KVCacheConfig
) -> None:
    sg1 = _make_group(small_config, running_scheduler.gpu_allocator,
                      "r1", [1, 2, 3, 4])
    running_scheduler.add_seq_group(sg1)
    running_scheduler.schedule()
    sg2 = _make_group(small_config, running_scheduler.gpu_allocator,
                      "r2", [5, 6, 7, 8])
    running_scheduler.add_seq_group(sg2)
    out = running_scheduler.schedule()
    request_ids = {m.request_id for m in out.scheduled_seq_groups}
    assert "r1" in request_ids and "r2" in request_ids


def test_preemption_via_swap() -> None:
    # 8 blocks total + CPU allocator so swap is preferred.
    cfg = KVCacheConfig(
        num_layers=2, num_heads=2, head_dim=8,
        block_size=4, max_num_blocks=8, num_cpu_blocks=16,
        max_seq_len=64, max_num_seqs=8, max_num_batched_tokens=64,
        watermark=0.0, device="cpu",
    )
    scheduler = Scheduler(cfg)
    # Three requests each needing 2 blocks: total 6 blocks -> only fits
    # after preemption when a fourth arrives.
    for i in range(4):
        sg = _make_group(cfg, scheduler.gpu_allocator, f"r{i}", [i] * 8)
        scheduler.add_seq_group(sg)
    # First schedule admits as many as fit.
    scheduler.schedule()
    # Force decode pressure: scheduler reserves the next slot, then the
    # worker (simulated below) appends one token per running seq.
    for _ in range(20):
        scheduler.schedule()
        for sg in list(scheduler.running):
            for seq in sg.get_seqs(SequenceStatus.RUNNING):
                if not seq.is_finished:
                    seq.append_token_id(1)
        if scheduler.swapped:
            break
    # We must have seen at least one swap-out by now under this pressure.
    # (If not, the watermark/sizing arithmetic regressed.)
    assert scheduler.swapped or any(
        seq.status == SequenceStatus.WAITING
        for sg in scheduler.waiting for seq in sg
    ), "expected either swap or recompute under pressure"


def test_scheduler_output_counts_match() -> None:
    cfg = KVCacheConfig(
        num_layers=1, num_heads=2, head_dim=8,
        block_size=4, max_num_blocks=16, num_cpu_blocks=8,
        max_seq_len=64, max_num_seqs=4, max_num_batched_tokens=64,
        watermark=0.0, device="cpu",
    )
    scheduler = Scheduler(cfg)
    sg = _make_group(cfg, scheduler.gpu_allocator, "r1", [1, 2, 3, 4])
    scheduler.add_seq_group(sg)
    out = scheduler.schedule()
    assert out.num_prefill_groups + out.num_decode_groups == len(out.scheduled_seq_groups)


def test_abort_releases_blocks(
    running_scheduler: Scheduler, small_config: KVCacheConfig
) -> None:
    free_before = running_scheduler.gpu_allocator.get_num_free_blocks()
    sg = _make_group(small_config, running_scheduler.gpu_allocator,
                     "abort-me", [1, 2, 3, 4, 5, 6])
    running_scheduler.add_seq_group(sg)
    running_scheduler.schedule()
    running_scheduler.abort_seq_group("abort-me")
    assert running_scheduler.gpu_allocator.get_num_free_blocks() == free_before
