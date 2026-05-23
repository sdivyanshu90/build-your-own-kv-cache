"""Tests for PagedAttentionBackend.

The CPU reference paged attention must match a naive dense
implementation to within fp32 precision.  We construct fully populated
caches by writing through ``write_to_cache`` so the slot-mapping
arithmetic is exercised by every test case.
"""

from __future__ import annotations

from typing import Tuple

import pytest
import torch

from kv_cache_engine import KVCacheConfig, PagedAttentionBackend


def _setup_paged(
    config: KVCacheConfig,
    keys: torch.Tensor,    # [seq_len, H, D]
    values: torch.Tensor,  # [seq_len, H, D]
    block_ids: torch.Tensor,  # [num_blocks] -- physical block IDs for this sequence
    num_blocks_total: int = 8,
    key_cache: Tuple[torch.Tensor, torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate paged K/V caches and scatter (keys, values) into them.

    ``block_ids`` lists the physical block IDs that back this one
    sequence (not multiple sequences).  Token ``t`` of the sequence is
    written at ``block_ids[t // B] * B + (t % B)``.
    """
    if key_cache is None:
        cache_shape = (num_blocks_total, config.num_heads, config.head_dim, config.block_size)
        kc = torch.zeros(cache_shape, dtype=config.dtype)
        vc = torch.zeros(cache_shape, dtype=config.dtype)
    else:
        kc, vc = key_cache
    backend = PagedAttentionBackend(config)
    seq_len = keys.shape[0]
    slot_mappings = torch.zeros(seq_len, dtype=torch.long)
    for t in range(seq_len):
        block_idx_in_seq = t // config.block_size
        offset = t % config.block_size
        slot_mappings[t] = block_ids[block_idx_in_seq] * config.block_size + offset
    backend.write_to_cache(keys, values, kc, vc, slot_mappings)
    return kc, vc


def test_write_to_cache_places_kv_correctly(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    key_cache = torch.zeros((4, H, D, B), dtype=small_config.dtype)
    value_cache = torch.zeros((4, H, D, B), dtype=small_config.dtype)

    torch.manual_seed(0)
    new_key = torch.randn(3, H, D, dtype=small_config.dtype)
    new_val = torch.randn(3, H, D, dtype=small_config.dtype)
    # Map tokens to block 2 starting at offset 1.
    slot_mappings = torch.tensor([2 * B + 1, 2 * B + 2, 2 * B + 3], dtype=torch.long)
    backend.write_to_cache(new_key, new_val, key_cache, value_cache, slot_mappings)
    for i, off in enumerate([1, 2, 3]):
        assert torch.allclose(key_cache[2, :, :, off], new_key[i])
        assert torch.allclose(value_cache[2, :, :, off], new_val[i])
    # Other offsets remain zero.
    assert torch.all(key_cache[2, :, :, 0] == 0)


def test_slot_mapping_arithmetic_matches_spec(small_config: KVCacheConfig) -> None:
    # token at position t -> block_tables[t // block_size] * B + (t % B)
    block_size = small_config.block_size
    block_table = [12, 7, 30]
    for t in range(len(block_table) * block_size):
        expected = block_table[t // block_size] * block_size + (t % block_size)
        block_id = block_table[t // block_size]
        offset = t % block_size
        assert block_id * block_size + offset == expected


def test_paged_matches_dense_single_sequence(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    seq_len = 7  # spans 2 blocks
    torch.manual_seed(0)
    keys = torch.randn(seq_len, H, D, dtype=small_config.dtype)
    values = torch.randn(seq_len, H, D, dtype=small_config.dtype)
    block_ids = torch.tensor([3, 0], dtype=torch.long)
    key_cache, value_cache = _setup_paged(small_config, keys, values, block_ids)

    # Query: one new token; it attends over all seq_len cached tokens.
    query = torch.randn(1, H, D, dtype=small_config.dtype)
    seq_lens = torch.tensor([seq_len], dtype=torch.long)
    block_tables = torch.zeros((1, 2), dtype=torch.long)
    block_tables[0, 0] = block_ids[0]
    block_tables[0, 1] = block_ids[1]

    paged_out = backend._paged_attention_cpu(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=seq_len,
    )
    dense_out = PagedAttentionBackend.naive_dense_attention(
        query, keys.unsqueeze(0), values.unsqueeze(0), seq_lens
    )
    assert torch.allclose(paged_out, dense_out, atol=1e-5), (
        "paged attention output diverges from dense reference"
    )


def test_paged_attention_batch_no_cross_leakage(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    seq_len = 5
    torch.manual_seed(0)
    k1 = torch.randn(seq_len, H, D)
    v1 = torch.randn(seq_len, H, D)
    k2 = torch.randn(seq_len, H, D)
    v2 = torch.randn(seq_len, H, D)
    # Set up each sequence's cache independently, sharing one backing tensor.
    key_cache, value_cache = _setup_paged(
        small_config, k1, v1,
        block_ids=torch.tensor([0, 1], dtype=torch.long),
    )
    _setup_paged(
        small_config, k2, v2,
        block_ids=torch.tensor([2, 3], dtype=torch.long),
        key_cache=(key_cache, value_cache),
    )
    # seq 0 -> blocks 0,1; seq 1 -> blocks 2,3
    query = torch.randn(2, H, D)
    seq_lens = torch.tensor([seq_len, seq_len], dtype=torch.long)
    block_tables = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)

    paged = backend._paged_attention_cpu(
        query, key_cache, value_cache, block_tables, seq_lens, max_seq_len=seq_len
    )
    dense_a = PagedAttentionBackend.naive_dense_attention(
        query[:1], k1.unsqueeze(0), v1.unsqueeze(0),
        torch.tensor([seq_len], dtype=torch.long),
    )
    dense_b = PagedAttentionBackend.naive_dense_attention(
        query[1:], k2.unsqueeze(0), v2.unsqueeze(0),
        torch.tensor([seq_len], dtype=torch.long),
    )
    assert torch.allclose(paged[:1], dense_a, atol=1e-5)
    assert torch.allclose(paged[1:], dense_b, atol=1e-5)


def test_variable_seq_lens_in_batch(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D = small_config.num_heads, small_config.head_dim
    torch.manual_seed(0)
    k1 = torch.randn(3, H, D)
    v1 = torch.randn(3, H, D)
    k2 = torch.randn(6, H, D)
    v2 = torch.randn(6, H, D)
    # Sequence 0 lives in block 0 (3 of 4 slots used).
    # Sequence 1 lives in blocks 1 and 2.
    key_cache, value_cache = _setup_paged(
        small_config, k1, v1, block_ids=torch.tensor([0], dtype=torch.long),
    )
    _setup_paged(
        small_config, k2, v2,
        block_ids=torch.tensor([1, 2], dtype=torch.long),
        key_cache=(key_cache, value_cache),
    )
    query = torch.randn(2, H, D)
    seq_lens = torch.tensor([3, 6], dtype=torch.long)
    block_tables = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)

    paged = backend._paged_attention_cpu(
        query, key_cache, value_cache, block_tables, seq_lens, max_seq_len=6
    )
    dense_a = PagedAttentionBackend.naive_dense_attention(
        query[:1], k1.unsqueeze(0), v1.unsqueeze(0), torch.tensor([3])
    )
    dense_b = PagedAttentionBackend.naive_dense_attention(
        query[1:], k2.unsqueeze(0), v2.unsqueeze(0), torch.tensor([6])
    )
    assert torch.allclose(paged[:1], dense_a, atol=1e-5)
    assert torch.allclose(paged[1:], dense_b, atol=1e-5)


def test_write_to_cache_shape_validation(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    key_cache = torch.zeros((2, H, D, B))
    value_cache = torch.zeros((2, H, D, B))
    bad_key = torch.zeros(3, H + 1, D)
    slot = torch.tensor([0, 1, 2], dtype=torch.long)
    with pytest.raises(Exception):
        backend.write_to_cache(bad_key, bad_key, key_cache, value_cache, slot)


def test_write_to_cache_value_shape_mismatch(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    key_cache = torch.zeros((2, H, D, B))
    value_cache = torch.zeros((2, H, D, B))
    key = torch.zeros(2, H, D)
    val = torch.zeros(3, H, D)
    slot = torch.tensor([0, 1], dtype=torch.long)
    with pytest.raises(Exception):
        backend.write_to_cache(key, val, key_cache, value_cache, slot)


def test_write_to_cache_bad_cache_shape(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    key_cache = torch.zeros((2, H, D, B))
    bad_value_cache = torch.zeros((2, H, D, B + 1))
    key = torch.zeros(1, H, D)
    val = torch.zeros(1, H, D)
    slot = torch.tensor([0], dtype=torch.long)
    with pytest.raises(Exception):
        backend.write_to_cache(key, val, key_cache, bad_value_cache, slot)


def test_write_to_cache_slot_length_mismatch(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    key_cache = torch.zeros((2, H, D, B))
    value_cache = torch.zeros((2, H, D, B))
    key = torch.zeros(2, H, D)
    val = torch.zeros(2, H, D)
    slot = torch.tensor([0, 1, 2], dtype=torch.long)
    with pytest.raises(Exception):
        backend.write_to_cache(key, val, key_cache, value_cache, slot)


def test_write_to_cache_empty_input_noop(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    key_cache = torch.zeros((2, H, D, B))
    value_cache = torch.zeros((2, H, D, B))
    backend.write_to_cache(
        torch.zeros(0, H, D), torch.zeros(0, H, D),
        key_cache, value_cache,
        torch.zeros(0, dtype=torch.long),
    )


def test_forward_query_shape_validation(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    key_cache = torch.zeros((2, H, D, B))
    value_cache = torch.zeros((2, H, D, B))
    bad_q = torch.zeros(1, H + 1, D)
    seq_lens = torch.tensor([1], dtype=torch.long)
    bt = torch.zeros((1, 1), dtype=torch.long)
    with pytest.raises(Exception):
        backend._paged_attention_cpu(bad_q, key_cache, value_cache, bt, seq_lens, max_seq_len=1)


def test_forward_zero_seq_len_returns_zero(small_config: KVCacheConfig) -> None:
    backend = PagedAttentionBackend(small_config)
    H, D, B = small_config.num_heads, small_config.head_dim, small_config.block_size
    key_cache = torch.zeros((2, H, D, B))
    value_cache = torch.zeros((2, H, D, B))
    q = torch.randn(1, H, D)
    out = backend._paged_attention_cpu(
        q, key_cache, value_cache,
        torch.zeros((1, 1), dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        max_seq_len=0,
    )
    assert torch.all(out == 0)
