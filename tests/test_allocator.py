"""Tests for the BlockAllocator (and its Gpu/Cpu subclasses).

We treat the allocator as the single source of truth for memory
bookkeeping; every other component leans on the invariants checked
here.  Stress tests guarantee that no slow leaks accumulate over many
allocate/free cycles.
"""

from __future__ import annotations

import pytest

from kv_cache_engine import (
    BlockAllocatorError,
    BlockDevice,
    CpuBlockAllocator,
    GpuBlockAllocator,
)


def test_free_list_starts_with_correct_count() -> None:
    allocator = GpuBlockAllocator(num_blocks=16)
    assert allocator.get_num_free_blocks() == 16
    assert allocator.get_num_allocated_blocks() == 0


def test_allocate_returns_unique_block_ids() -> None:
    allocator = GpuBlockAllocator(num_blocks=8)
    ids = {allocator.allocate().block_id for _ in range(8)}
    assert ids == set(range(8)), f"expected all 8 IDs, got {sorted(ids)}"
    assert allocator.get_num_free_blocks() == 0


def test_free_returns_block_to_pool() -> None:
    allocator = GpuBlockAllocator(num_blocks=4)
    block = allocator.allocate()
    assert allocator.get_num_free_blocks() == 3
    allocator.free(block)
    assert allocator.get_num_free_blocks() == 4


def test_allocate_after_full_raises() -> None:
    allocator = GpuBlockAllocator(num_blocks=2)
    allocator.allocate()
    allocator.allocate()
    with pytest.raises(BlockAllocatorError, match="exhausted"):
        allocator.allocate()


def test_fork_increments_ref_count() -> None:
    allocator = GpuBlockAllocator(num_blocks=4)
    block = allocator.allocate()
    forked = allocator.fork(block)
    assert forked is block, "fork should return the same physical block"
    assert block.ref_count == 2


def test_free_decrements_but_keeps_alive_when_shared() -> None:
    allocator = GpuBlockAllocator(num_blocks=4)
    block = allocator.allocate()
    allocator.fork(block)
    assert block.ref_count == 2
    free_before = allocator.get_num_free_blocks()
    allocator.free(block)
    assert block.ref_count == 1
    assert allocator.get_num_free_blocks() == free_before, \
        "shared block must not return to the free list"


def test_free_at_ref_count_one_returns_to_pool() -> None:
    allocator = GpuBlockAllocator(num_blocks=4)
    block = allocator.allocate()
    assert block.ref_count == 1
    allocator.free(block)
    assert block.ref_count == 0
    assert block.block_id in allocator.get_all_free_block_ids()


def test_fork_of_free_block_raises() -> None:
    allocator = GpuBlockAllocator(num_blocks=4)
    block = allocator.allocate()
    allocator.free(block)
    with pytest.raises(BlockAllocatorError):
        allocator.fork(block)


def test_double_free_raises() -> None:
    allocator = GpuBlockAllocator(num_blocks=4)
    block = allocator.allocate()
    allocator.free(block)
    with pytest.raises(ValueError):
        allocator.free(block)


def test_cpu_allocator_tags_blocks_correctly() -> None:
    allocator = CpuBlockAllocator(num_blocks=2)
    block = allocator.allocate()
    assert block.device == BlockDevice.CPU


def test_cannot_free_to_wrong_device_allocator() -> None:
    gpu = GpuBlockAllocator(num_blocks=2)
    cpu = CpuBlockAllocator(num_blocks=2)
    gpu_block = gpu.allocate()
    with pytest.raises(BlockAllocatorError):
        cpu.free(gpu_block)


@pytest.mark.parametrize("rounds", [10, 100])
def test_stress_alloc_free_no_leak(rounds: int) -> None:
    allocator = GpuBlockAllocator(num_blocks=32)
    for _ in range(rounds):
        blocks = [allocator.allocate() for _ in range(32)]
        assert allocator.get_num_free_blocks() == 0
        for b in blocks:
            allocator.free(b)
        assert allocator.get_num_free_blocks() == 32


def test_get_block_returns_owned_instance() -> None:
    allocator = GpuBlockAllocator(num_blocks=4)
    block = allocator.allocate()
    looked_up = allocator.get_block(block.block_id)
    assert looked_up is block


def test_get_block_unknown_id_raises() -> None:
    allocator = GpuBlockAllocator(num_blocks=2)
    with pytest.raises(BlockAllocatorError):
        allocator.get_block(999)


def test_zero_num_blocks_rejected() -> None:
    with pytest.raises(BlockAllocatorError):
        GpuBlockAllocator(num_blocks=0)
