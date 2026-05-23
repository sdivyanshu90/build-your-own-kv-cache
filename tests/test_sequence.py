"""Tests for Sequence and SequenceGroup."""

from __future__ import annotations

import pytest

from kv_cache_engine import (
    BlockTable,
    GpuBlockAllocator,
    SamplingParams,
    Sequence,
    SequenceGroup,
    SequenceStatus,
)


def _make_seq(prompt_len: int, max_tokens: int, allocator: GpuBlockAllocator) -> Sequence:
    params = SamplingParams(max_tokens=max_tokens)
    bt = BlockTable(block_size=4, allocator=allocator)
    prompt = list(range(prompt_len))
    bt.allocate(prompt_len)
    return Sequence(prompt_token_ids=prompt, sampling_params=params, block_table=bt)


def test_sequence_initial_state(gpu_block_allocator: GpuBlockAllocator) -> None:
    seq = _make_seq(prompt_len=5, max_tokens=10, allocator=gpu_block_allocator)
    assert seq.status == SequenceStatus.WAITING
    assert seq.get_prompt_len() == 5
    assert seq.get_output_len() == 0
    assert seq.get_len() == 5


def test_append_token_grows_block_table(gpu_block_allocator: GpuBlockAllocator) -> None:
    seq = _make_seq(prompt_len=4, max_tokens=10, allocator=gpu_block_allocator)
    n_blocks_before = seq.block_table.num_blocks
    seq.append_token_id(42)
    assert seq.get_output_len() == 1
    # Block table grew by exactly one block (prompt filled the first one).
    assert seq.block_table.num_blocks == n_blocks_before + 1


def test_check_stop_max_tokens(gpu_block_allocator: GpuBlockAllocator) -> None:
    seq = _make_seq(prompt_len=4, max_tokens=2, allocator=gpu_block_allocator)
    seq.append_token_id(1)
    assert not seq.check_stop()
    seq.append_token_id(2)
    assert seq.check_stop()
    assert seq.status == SequenceStatus.FINISHED_LENGTH_CAPPED


def test_check_stop_eos(gpu_block_allocator: GpuBlockAllocator) -> None:
    params = SamplingParams(max_tokens=10, stop_token_ids=[7])
    bt = BlockTable(block_size=4, allocator=gpu_block_allocator)
    bt.allocate(4)
    seq = Sequence(
        prompt_token_ids=[1, 2, 3, 4],
        sampling_params=params,
        block_table=bt,
    )
    seq.append_token_id(7)
    assert seq.check_stop()
    assert seq.status == SequenceStatus.FINISHED_STOPPED


def test_cannot_append_after_finish(gpu_block_allocator: GpuBlockAllocator) -> None:
    seq = _make_seq(prompt_len=4, max_tokens=1, allocator=gpu_block_allocator)
    seq.append_token_id(1)
    seq.check_stop()
    with pytest.raises(RuntimeError):
        seq.append_token_id(2)


def test_sequence_group_membership(
    sample_sequence: Sequence, default_sampling_params: SamplingParams
) -> None:
    group = SequenceGroup(
        request_id="r1", seqs=[sample_sequence],
        sampling_params=default_sampling_params,
    )
    assert group.get_num_seqs() == 1
    assert group.get_num_seqs(SequenceStatus.WAITING) == 1
    assert not group.is_finished()


def test_sampling_params_validation() -> None:
    with pytest.raises(ValueError):
        SamplingParams(max_tokens=0)
    with pytest.raises(ValueError):
        SamplingParams(n=0)
    with pytest.raises(ValueError):
        SamplingParams(n=4, best_of=2)
    with pytest.raises(ValueError):
        SamplingParams(top_p=1.5)


def test_fork_shares_blocks(
    gpu_block_allocator: GpuBlockAllocator
) -> None:
    seq = _make_seq(prompt_len=4, max_tokens=10, allocator=gpu_block_allocator)
    child = seq.fork()
    assert child.seq_id != seq.seq_id
    parent_blocks = seq.block_table.get_physical_block_ids()
    child_blocks = child.block_table.get_physical_block_ids()
    assert parent_blocks == child_blocks
    for bid in parent_blocks:
        assert gpu_block_allocator.get_block(bid).ref_count == 2
