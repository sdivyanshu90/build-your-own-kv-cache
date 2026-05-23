"""Tests for the CacheEngine: tensor shapes, swap, and CoW copy."""

from __future__ import annotations

import pytest
import torch

from kv_cache_engine import CacheEngine, KVCacheConfig


@pytest.fixture
def engine(small_config: KVCacheConfig) -> CacheEngine:
    return CacheEngine(small_config)


def test_allocate_gpu_cache_shapes(small_config: KVCacheConfig, engine: CacheEngine) -> None:
    assert len(engine.gpu_cache) == small_config.num_layers
    for key, value in engine.gpu_cache:
        expected_shape = (
            small_config.max_num_blocks,
            small_config.num_heads,
            small_config.head_dim,
            small_config.block_size,
        )
        assert tuple(key.shape) == expected_shape
        assert tuple(value.shape) == expected_shape
        assert key.dtype == small_config.dtype


def test_cpu_cache_allocated_when_requested(engine: CacheEngine, small_config: KVCacheConfig) -> None:
    assert len(engine.cpu_cache) == small_config.num_layers


def test_get_cache_block_size_matches_config(small_config: KVCacheConfig) -> None:
    assert CacheEngine.get_cache_block_size(small_config) == small_config.bytes_per_block()


def test_get_num_gpu_blocks() -> None:
    cfg = KVCacheConfig(
        num_layers=4, num_heads=8, head_dim=64,
        block_size=16, max_num_blocks=4096,
        num_cpu_blocks=0, dtype=torch.float16,
        device="cpu",
    )
    n = CacheEngine.get_num_gpu_blocks(cfg, available_memory_gb=1.0)
    expected = int((cfg.gpu_memory_utilization * (1024 ** 3)) // cfg.bytes_per_block())
    assert n == expected


def test_swap_round_trip_byte_identical(engine: CacheEngine, small_config: KVCacheConfig) -> None:
    # Stamp recognisable bytes into GPU block 3, swap out to CPU 5,
    # zero out the GPU block, then swap back in and check equality.
    layer = 0
    gpu_key, gpu_val = engine.gpu_cache[layer]
    torch.manual_seed(0)
    gpu_key[3] = torch.randn_like(gpu_key[3])
    gpu_val[3] = torch.randn_like(gpu_val[3])
    expected_key = gpu_key[3].clone()
    expected_val = gpu_val[3].clone()

    engine.swap_out({3: 5})
    gpu_key[3].zero_()
    gpu_val[3].zero_()

    engine.swap_in({5: 3})
    assert torch.equal(gpu_key[3], expected_key), "swap round trip altered K"
    assert torch.equal(gpu_val[3], expected_val), "swap round trip altered V"


def test_copy_fanout(engine: CacheEngine) -> None:
    # Populate src block, then copy to two destinations.
    layer = 1
    key, val = engine.gpu_cache[layer]
    torch.manual_seed(1)
    key[0] = torch.randn_like(key[0])
    val[0] = torch.randn_like(val[0])
    engine.copy({0: [1, 2]})
    assert torch.equal(key[0], key[1])
    assert torch.equal(key[0], key[2])
    assert torch.equal(val[0], val[1])


def test_swap_in_without_cpu_cache_raises() -> None:
    cfg = KVCacheConfig(
        num_layers=2, num_heads=4, head_dim=16,
        block_size=4, max_num_blocks=8, num_cpu_blocks=0,
        dtype=torch.float32, device="cpu",
    )
    engine = CacheEngine(cfg)
    with pytest.raises(Exception):
        engine.swap_in({0: 1})


def test_swap_in_empty_dict_is_noop(engine: CacheEngine) -> None:
    # Should not raise even with no CPU traffic.
    engine.swap_in({})
    engine.swap_out({})
    engine.copy({})
