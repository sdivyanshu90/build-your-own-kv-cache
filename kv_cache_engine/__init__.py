"""KV-cache paging engine -- the public API surface.

Importing anything from this package is enough to use the engine in
tests and small driver scripts.  The internal modules follow a strict
DAG order so there are no circular imports:

    config -> block -> allocator -> block_table -> sequence
      -> radix_tree -> prefix_cache -> cache_engine -> attention
      -> scheduler
"""

from __future__ import annotations

from .allocator import (
    BlockAllocator,
    BlockAllocatorError,
    CpuBlockAllocator,
    GpuBlockAllocator,
)
from .attention import AttentionBackendError, PagedAttentionBackend
from .block import (
    INVALID_BLOCK_ID,
    BlockDevice,
    BlockStatus,
    LogicalBlock,
    PhysicalBlock,
)
from .block_table import BlockTable, BlockTableError
from .cache_engine import CacheEngine, CacheEngineError
from .config import KVCacheConfig, KVCacheConfigError
from .prefix_cache import PrefixCache
from .radix_tree import RadixTree, RadixTreeNode
from .scheduler import (
    AllocStatus,
    Scheduler,
    SchedulerError,
    SchedulerOutput,
)
from .sequence import (
    PreemptionMode,
    SamplingParams,
    Sequence,
    SequenceGroup,
    SequenceGroupMetadata,
    SequenceStatus,
)
from .utils import KVCacheMetrics, MetricsCollector, Profiler

__version__ = "0.1.0"

__all__ = [
    # config
    "KVCacheConfig",
    "KVCacheConfigError",
    # block primitives
    "PhysicalBlock",
    "LogicalBlock",
    "BlockStatus",
    "BlockDevice",
    "INVALID_BLOCK_ID",
    # allocators
    "BlockAllocator",
    "BlockAllocatorError",
    "GpuBlockAllocator",
    "CpuBlockAllocator",
    # tables / sequences
    "BlockTable",
    "BlockTableError",
    "Sequence",
    "SequenceGroup",
    "SequenceGroupMetadata",
    "SequenceStatus",
    "SamplingParams",
    "PreemptionMode",
    # prefix cache
    "PrefixCache",
    "RadixTree",
    "RadixTreeNode",
    # cache engine + attention
    "CacheEngine",
    "CacheEngineError",
    "PagedAttentionBackend",
    "AttentionBackendError",
    # scheduler
    "Scheduler",
    "SchedulerError",
    "SchedulerOutput",
    "AllocStatus",
    # utils
    "KVCacheMetrics",
    "MetricsCollector",
    "Profiler",
]
