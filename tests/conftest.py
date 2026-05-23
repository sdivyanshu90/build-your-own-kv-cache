"""Shared pytest fixtures for the KV cache engine test suite."""

from __future__ import annotations

import random
from typing import List

import pytest
import torch

from kv_cache_engine import (
    BlockTable,
    CpuBlockAllocator,
    GpuBlockAllocator,
    KVCacheConfig,
    PagedAttentionBackend,
    PrefixCache,
    SamplingParams,
    Scheduler,
    Sequence,
    SequenceGroup,
)


@pytest.fixture(autouse=True)
def _deterministic_torch():
    """Make every test deterministic by default."""
    torch.manual_seed(42)
    random.seed(42)
    yield


@pytest.fixture
def small_config() -> KVCacheConfig:
    return KVCacheConfig(
        num_layers=4,
        num_heads=8,
        head_dim=64,
        block_size=4,
        max_num_blocks=128,
        num_cpu_blocks=64,
        dtype=torch.float32,
        max_seq_len=256,
        max_num_seqs=32,
        max_num_batched_tokens=512,
        watermark=0.0,
        device="cpu",
    )


@pytest.fixture
def medium_config() -> KVCacheConfig:
    return KVCacheConfig(
        num_layers=8,
        num_heads=16,
        head_dim=64,
        block_size=16,
        max_num_blocks=512,
        num_cpu_blocks=256,
        dtype=torch.float32,
        max_seq_len=2048,
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        watermark=0.0,
        device="cpu",
    )


@pytest.fixture
def gpu_block_allocator(small_config: KVCacheConfig) -> GpuBlockAllocator:
    return GpuBlockAllocator(num_blocks=small_config.max_num_blocks)


@pytest.fixture
def cpu_block_allocator(small_config: KVCacheConfig) -> CpuBlockAllocator:
    return CpuBlockAllocator(num_blocks=small_config.num_cpu_blocks)


@pytest.fixture
def empty_block_table(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> BlockTable:
    return BlockTable(small_config.block_size, gpu_block_allocator)


@pytest.fixture
def block_table_with_tokens(
    small_config: KVCacheConfig, gpu_block_allocator: GpuBlockAllocator
) -> BlockTable:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    bt.allocate(10)  # 10 tokens -> 3 blocks at block_size=4
    return bt


@pytest.fixture
def default_sampling_params() -> SamplingParams:
    return SamplingParams(max_tokens=16, n=1)


@pytest.fixture
def sample_sequence(
    small_config: KVCacheConfig,
    gpu_block_allocator: GpuBlockAllocator,
    default_sampling_params: SamplingParams,
) -> Sequence:
    bt = BlockTable(small_config.block_size, gpu_block_allocator)
    prompt_ids = list(range(7))
    bt.allocate(len(prompt_ids))
    return Sequence(
        prompt_token_ids=prompt_ids,
        sampling_params=default_sampling_params,
        block_table=bt,
    )


@pytest.fixture
def sample_sequence_group(
    sample_sequence: Sequence,
    default_sampling_params: SamplingParams,
) -> SequenceGroup:
    return SequenceGroup(
        request_id="req-0",
        seqs=[sample_sequence],
        sampling_params=default_sampling_params,
    )


@pytest.fixture
def prefix_cache(small_config: KVCacheConfig) -> PrefixCache:
    return PrefixCache(block_size=small_config.block_size, enabled=True)


@pytest.fixture
def attention_backend(small_config: KVCacheConfig) -> PagedAttentionBackend:
    return PagedAttentionBackend(config=small_config)


@pytest.fixture
def running_scheduler(small_config: KVCacheConfig) -> Scheduler:
    return Scheduler(config=small_config)


def make_prompt(seed: int, length: int) -> List[int]:
    """Deterministic random prompt for use in tests."""
    rng = random.Random(seed)
    return [rng.randint(1, 32000) for _ in range(length)]
