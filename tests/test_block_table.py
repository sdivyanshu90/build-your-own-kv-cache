"""Tests for BlockTable - the per-sequence page-table.

These tests verify the slot-mapping arithmetic, fork/CoW semantics, and
that block lifecycles flow correctly between BlockTable and its
allocator.
"""

from __future__ import annotations

import pytest

from kv_cache_engine import (
    BlockTable,
    BlockTableError,
    GpuBlockAllocator,
)
from kv_cache_engine.config import KVCacheConfig


def test_empty_block_table_has_zero_blocks(empty_block_table: BlockTable) -> None:
    assert empty_block_table.num_blocks == 0
    assert empty_block_table.num_total_slots == 0
    assert empty_block_table.num_filled_slots == 0


@pytest.mark.parametrize(
    "num_tokens, expected_blocks",
    [(0, 0), (1, 1), (4, 1), (5, 2), (8, 2), (9, 3), (13, 4)],
)
def test_num_required_blocks(
    empty_block_table: BlockTable, num_tokens: int, expected_blocks: int
) -> None:
    assert empty_block_table.num_required_blocks(num_tokens) == expected_blocks


def test_allocate_reserves_ceiled_blocks(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> None:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    free_before = gpu_block_allocator.get_num_free_blocks()
    bt.allocate(10)  # 10 tokens at block_size=4 -> 3 blocks
    assert bt.num_blocks == 3
    assert bt.num_filled_slots == 10
    assert gpu_block_allocator.get_num_free_blocks() == free_before - 3


def test_get_physical_block_ids_is_ordered(
    block_table_with_tokens: BlockTable,
) -> None:
    ids = block_table_with_tokens.get_physical_block_ids()
    assert len(ids) == block_table_with_tokens.num_blocks
    # IDs must be in the order they were allocated.
    assert ids == sorted(ids)


def test_append_token_slots_returns_block_and_offset(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> None:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    bt.allocate(2)  # 2 of 4 slots in block 0 used
    slots = bt.append_token_slots(3)
    assert len(slots) == 3
    block_ids = [b for b, _ in slots]
    offsets = [o for _, o in slots]
    # first two tokens fill block 0 at offsets 2,3; third spills into a new block
    assert block_ids[0] == block_ids[1]
    assert block_ids[2] != block_ids[0]
    assert offsets == [2, 3, 0]


def test_slot_sequences_are_correct_across_block_boundaries(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> None:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    # Allocate 10 tokens one at a time.
    all_slots = []
    for _ in range(10):
        all_slots.extend(bt.append_token_slots(1))
    # Every block must hold exactly block_size offsets in order.
    assert [o for _, o in all_slots] == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]


def test_filling_a_block_exactly_triggers_no_extra_alloc(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> None:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    bt.allocate(4)
    assert bt.num_blocks == 1


def test_one_extra_token_triggers_new_block(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> None:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    bt.allocate(4)
    bt.append_token_slots(1)
    assert bt.num_blocks == 2


def test_fork_shares_blocks(
    block_table_with_tokens: BlockTable,
    gpu_block_allocator: GpuBlockAllocator,
) -> None:
    forked = block_table_with_tokens.fork()
    src_ids = block_table_with_tokens.get_physical_block_ids()
    dst_ids = forked.get_physical_block_ids()
    assert src_ids == dst_ids, "forked table must share the same physical blocks"
    for bid in src_ids:
        block = gpu_block_allocator.get_block(bid)
        assert block.ref_count == 2


def test_cow_on_write_after_fork(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> None:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    bt.allocate(2)  # one block, half full
    forked = bt.fork()
    cow = bt.ensure_last_block_not_shared()
    assert cow is not None, "tail block is shared, must trigger CoW"
    old_id, new_id = cow
    assert old_id != new_id
    # The original table now has its own private tail.
    assert bt.get_physical_block_ids()[-1] == new_id
    assert forked.get_physical_block_ids()[-1] == old_id
    # The shared block is back to ref_count == 1 on each side.
    assert gpu_block_allocator.get_block(old_id).ref_count == 1
    assert gpu_block_allocator.get_block(new_id).ref_count == 1


def test_cow_noop_when_not_shared(block_table_with_tokens: BlockTable) -> None:
    assert block_table_with_tokens.ensure_last_block_not_shared() is None


def test_free_all_returns_blocks_and_decrements_refs(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> None:
    initial = gpu_block_allocator.get_num_free_blocks()
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    bt.allocate(5)
    bt.free_all()
    assert bt.num_blocks == 0
    assert gpu_block_allocator.get_num_free_blocks() == initial


def test_slot_for_position(small_config, gpu_block_allocator) -> None:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    bt.allocate(9)
    block0 = bt.get_physical_block_ids()[0]
    block2 = bt.get_physical_block_ids()[2]
    assert bt.slot_for_position(0) == (block0, 0)
    assert bt.slot_for_position(3) == (block0, 3)
    assert bt.slot_for_position(8) == (block2, 0)


def test_slot_for_position_out_of_range(block_table_with_tokens) -> None:
    with pytest.raises(BlockTableError):
        block_table_with_tokens.slot_for_position(9999)


def test_allocate_twice_raises(empty_block_table) -> None:
    empty_block_table.allocate(4)
    with pytest.raises(BlockTableError):
        empty_block_table.allocate(4)


def test_allocate_with_prefix_shares_prefix(
    small_config, gpu_block_allocator
) -> None:
    parent = BlockTable(small_config.block_size, gpu_block_allocator)
    parent.allocate(8)  # 2 prefix blocks
    prefix_ids = parent.get_physical_block_ids()
    child = BlockTable(small_config.block_size, gpu_block_allocator)
    child.allocate_with_prefix(prefix_ids, num_tokens=12)
    child_ids = child.get_physical_block_ids()
    assert child_ids[:2] == prefix_ids
    assert child_ids[2] not in prefix_ids
    for bid in prefix_ids:
        assert gpu_block_allocator.get_block(bid).ref_count == 2
