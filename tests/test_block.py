"""Tests for the PhysicalBlock / LogicalBlock primitives.

These exercise the invariants the rest of the engine depends on: that
ref-counting is symmetric, that LogicalBlock tracks its fill state
correctly, and that block equality is value-based rather than identity.
"""

from __future__ import annotations

import pytest

from kv_cache_engine import BlockDevice, BlockStatus, LogicalBlock, PhysicalBlock


def test_default_state_is_free() -> None:
    b = PhysicalBlock(block_id=0)
    assert b.is_free, "newly constructed block should be free"
    assert b.status == BlockStatus.FREE
    assert b.device == BlockDevice.GPU


def test_incref_changes_status_and_count() -> None:
    b = PhysicalBlock(block_id=0)
    b.incref()
    assert b.ref_count == 1
    assert b.status == BlockStatus.ALLOCATED
    assert not b.is_free


def test_decref_below_zero_raises() -> None:
    b = PhysicalBlock(block_id=0)
    with pytest.raises(ValueError):
        b.decref()


def test_decref_returns_to_free() -> None:
    b = PhysicalBlock(block_id=0)
    b.incref()
    b.incref()
    assert b.is_shared
    assert b.decref() == 1
    assert not b.is_free
    assert b.decref() == 0
    assert b.is_free
    assert b.status == BlockStatus.FREE


def test_equality_by_id_and_device() -> None:
    a = PhysicalBlock(block_id=5, device=BlockDevice.GPU)
    b = PhysicalBlock(block_id=5, device=BlockDevice.GPU)
    c = PhysicalBlock(block_id=5, device=BlockDevice.CPU)
    assert a == b
    assert a != c
    assert hash(a) == hash(b)


def test_logical_block_fills_until_full() -> None:
    phys = PhysicalBlock(block_id=0)
    phys.incref()
    lb = LogicalBlock(logical_index=0, block_size=4, physical_block=phys)
    assert lb.is_empty
    assert not lb.is_full
    appended = lb.append_tokens(3)
    assert appended == 3
    assert lb.num_filled_tokens == 3
    assert lb.num_empty_slots == 1
    appended = lb.append_tokens(10)  # asked for too many
    assert appended == 1, "should be capped at the remaining capacity"
    assert lb.is_full


@pytest.mark.parametrize("bad", [-1, -10])
def test_append_tokens_rejects_negative(bad: int) -> None:
    phys = PhysicalBlock(block_id=0)
    phys.incref()
    lb = LogicalBlock(logical_index=0, block_size=4, physical_block=phys)
    with pytest.raises(ValueError):
        lb.append_tokens(bad)


def test_touch_updates_timestamp_only() -> None:
    b = PhysicalBlock(block_id=0)
    b.incref()
    refs = b.ref_count
    before = b.last_accessed
    b.touch()
    assert b.ref_count == refs
    assert b.last_accessed >= before


def test_is_shared_property() -> None:
    b = PhysicalBlock(block_id=0)
    b.incref()
    assert not b.is_shared
    b.incref()
    assert b.is_shared
