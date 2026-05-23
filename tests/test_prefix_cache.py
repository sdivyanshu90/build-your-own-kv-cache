"""Tests for the radix-tree-backed prefix cache.

These verify both the structural invariants of the radix tree (edge
splits, shared paths) and the user-facing API on PrefixCache, including
LRU eviction behaviour.
"""

from __future__ import annotations

import time
from typing import List

import pytest

from kv_cache_engine import PrefixCache
from kv_cache_engine.radix_tree import RadixTree


def _tokens(*chunks: List[int]) -> List[int]:
    out: List[int] = []
    for chunk in chunks:
        out.extend(chunk)
    return out


def test_match_on_empty_cache_returns_zero(prefix_cache: PrefixCache) -> None:
    matched, blocks = prefix_cache.match_prefix([1, 2, 3, 4])
    assert matched == 0
    assert blocks == []


def test_insert_then_exact_match(prefix_cache: PrefixCache) -> None:
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 blocks at block_size=4
    prefix_cache.insert(tokens, [10, 11])
    matched, blocks = prefix_cache.match_prefix(tokens)
    assert matched == 8
    assert blocks == [10, 11]


def test_partial_prefix_match(prefix_cache: PrefixCache) -> None:
    prefix_cache.insert([1, 2, 3, 4, 5, 6, 7, 8], [10, 11])
    matched, blocks = prefix_cache.match_prefix([1, 2, 3, 4, 99, 100])
    assert matched == 4
    assert blocks == [10]


def test_two_sequences_share_prefix(prefix_cache: PrefixCache) -> None:
    base = [1, 2, 3, 4]
    prefix_cache.insert(base, [42])
    matched, blocks = prefix_cache.match_prefix(base + [9, 9, 9, 9])
    assert blocks == [42]


def test_no_shared_prefix_no_blocks(prefix_cache: PrefixCache) -> None:
    prefix_cache.insert([1, 2, 3, 4], [10])
    matched, blocks = prefix_cache.match_prefix([99, 99, 99, 99])
    assert matched == 0
    assert blocks == []


def test_lru_eviction_picks_oldest() -> None:
    tree = RadixTree(block_size=4)
    tree.insert([1, 2, 3, 4], [10])
    time.sleep(0.001)  # ensure timestamp ordering
    tree.insert([5, 6, 7, 8], [11])
    evicted = tree.evict_lru(1)
    assert evicted == [10], f"expected oldest block 10, got {evicted}"


def test_ref_counted_blocks_cannot_be_evicted() -> None:
    tree = RadixTree(block_size=4)
    tree.insert([1, 2, 3, 4], [10])
    tree.acquire([1, 2, 3, 4])
    evicted = tree.evict_lru(1)
    assert evicted == []
    tree.release([1, 2, 3, 4])
    evicted = tree.evict_lru(1)
    assert evicted == [10]


def test_radix_tree_shared_path_splits() -> None:
    tree = RadixTree(block_size=4)
    tree.insert([1, 1, 1, 1, 2, 2, 2, 2], [10, 11])
    tree.insert([1, 1, 1, 1, 3, 3, 3, 3], [20, 21])
    # Lookup of the first key still returns its blocks.
    m1, b1 = tree.match([1, 1, 1, 1, 2, 2, 2, 2])
    m2, b2 = tree.match([1, 1, 1, 1, 3, 3, 3, 3])
    assert b1 == [10, 11]
    assert b2 == [10, 21], (
        "the shared first block must be 10 in both subtrees after the split"
    )


def test_insert_disabled_cache_is_noop() -> None:
    pc = PrefixCache(block_size=4, enabled=False)
    pc.insert([1, 2, 3, 4], [42])
    matched, blocks = pc.match_prefix([1, 2, 3, 4])
    assert matched == 0
    assert blocks == []


def test_hit_rate_tracking() -> None:
    pc = PrefixCache(block_size=4)
    pc.insert([1, 2, 3, 4], [10])
    pc.match_prefix([1, 2, 3, 4])  # hit
    pc.match_prefix([9, 9, 9, 9])  # miss
    assert pc.hit_rate == pytest.approx(0.5)


def test_insert_length_validation() -> None:
    pc = PrefixCache(block_size=4)
    with pytest.raises(ValueError):
        pc.insert([1, 2, 3], [10])  # not enough tokens


def test_radix_tree_inserting_same_prefix_twice_is_idempotent() -> None:
    tree = RadixTree(block_size=4)
    tree.insert([1, 2, 3, 4], [10])
    tree.insert([1, 2, 3, 4], [10])
    matched, blocks = tree.match([1, 2, 3, 4])
    assert matched == 4
    assert blocks == [10]
    # Tree should not have duplicated paths.
    assert tree.num_nodes() == 2  # root + one child
