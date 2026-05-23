"""Owns the actual GPU / CPU KV-cache tensors.

The engine is responsible for *physical* memory.  The
:class:`~kv_cache_engine.allocator.BlockAllocator` hands out block IDs;
the :class:`CacheEngine` is what those IDs index into.

The tensors are organised per layer as a (key, value) pair:

* ``key_cache``: ``[num_blocks, num_heads, head_dim, block_size]``
* ``value_cache``: ``[num_blocks, num_heads, head_dim, block_size]``

This is the same layout vLLM uses, chosen so that the inner-most
dimension is the token slot -- which is what the paged-attention
kernel iterates over in its hottest loop.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import torch

from .config import KVCacheConfig

logger = logging.getLogger(__name__)


KVCacheTensor = Tuple[torch.Tensor, torch.Tensor]


class CacheEngineError(RuntimeError):
    """Raised on illegal cache-engine operations."""


class CacheEngine:
    """Owns the per-layer KV cache tensors and the swap path."""

    def __init__(
        self,
        config: KVCacheConfig,
        num_gpu_blocks: Optional[int] = None,
        num_cpu_blocks: Optional[int] = None,
    ) -> None:
        self.config = config
        self.num_gpu_blocks = num_gpu_blocks or config.max_num_blocks
        self.num_cpu_blocks = num_cpu_blocks or config.num_cpu_blocks
        self.dtype = config.dtype
        self.device = config.torch_device
        self.block_size = config.block_size
        self.num_layers = config.num_layers
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim

        if self.num_gpu_blocks <= 0:
            raise CacheEngineError(
                f"num_gpu_blocks must be positive, got {self.num_gpu_blocks}"
            )
        if self.num_cpu_blocks < 0:
            raise CacheEngineError(
                f"num_cpu_blocks must be non-negative, got {self.num_cpu_blocks}"
            )

        self.gpu_cache: List[KVCacheTensor] = self.allocate_gpu_cache()
        self.cpu_cache: List[KVCacheTensor] = (
            self.allocate_cpu_cache() if self.num_cpu_blocks > 0 else []
        )

        logger.debug(
            "CacheEngine: %d gpu blocks, %d cpu blocks, %d layers, "
            "bytes_per_block=%d",
            self.num_gpu_blocks,
            self.num_cpu_blocks,
            self.num_layers,
            config.bytes_per_block(),
        )

    # ------------------------------------------------------------------
    # Tensor allocation
    # ------------------------------------------------------------------
    def _shape(self, num_blocks: int) -> Tuple[int, ...]:
        # [num_blocks, num_heads, head_dim, block_size]
        return (num_blocks, self.num_heads, self.head_dim, self.block_size)

    def allocate_gpu_cache(self) -> List[KVCacheTensor]:
        """Allocate one (K, V) tensor pair per layer on the GPU device.

        We use ``torch.empty`` rather than ``torch.zeros`` because the
        contents are written before they are read.  Production deploys
        should additionally pin the memory via cudaMalloc.
        """
        shape = self._shape(self.num_gpu_blocks)
        caches: List[KVCacheTensor] = []
        for layer in range(self.num_layers):
            key = torch.empty(shape, dtype=self.dtype, device=self.device)
            value = torch.empty(shape, dtype=self.dtype, device=self.device)
            caches.append((key, value))
        return caches

    def allocate_cpu_cache(self) -> List[KVCacheTensor]:
        """Allocate the CPU swap tensors (pinned when on CUDA)."""
        shape = self._shape(self.num_cpu_blocks)
        pin = self.device.type == "cuda"
        caches: List[KVCacheTensor] = []
        for layer in range(self.num_layers):
            key = torch.empty(shape, dtype=self.dtype, pin_memory=pin)
            value = torch.empty(shape, dtype=self.dtype, pin_memory=pin)
            caches.append((key, value))
        return caches

    # ------------------------------------------------------------------
    # Swap / copy operations
    # ------------------------------------------------------------------
    def swap_in(
        self,
        src_to_dst: Dict[int, int],
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Move blocks from CPU swap space into the GPU cache.

        Args:
            src_to_dst: Mapping ``cpu_block_id -> gpu_block_id``.
            stream: Optional CUDA stream to issue the copies on.
        """
        if not src_to_dst:
            return
        if not self.cpu_cache:
            raise CacheEngineError("swap_in called but no CPU cache is allocated")
        self._move(
            src_to_dst,
            src_caches=self.cpu_cache,
            dst_caches=self.gpu_cache,
            stream=stream,
        )

    def swap_out(
        self,
        src_to_dst: Dict[int, int],
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Move blocks from the GPU cache into CPU swap space."""
        if not src_to_dst:
            return
        if not self.cpu_cache:
            raise CacheEngineError("swap_out called but no CPU cache is allocated")
        self._move(
            src_to_dst,
            src_caches=self.gpu_cache,
            dst_caches=self.cpu_cache,
            stream=stream,
        )

    def copy(
        self,
        src_to_dsts: Dict[int, List[int]],
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Copy GPU blocks (CoW fan-out).

        Each src block may be copied to many dst blocks -- this matches
        the signature emitted by the scheduler on a beam-search fork.
        """
        if not src_to_dsts:
            return
        # Streams are only meaningful on CUDA; on CPU we just fall through.
        ctx = (
            torch.cuda.stream(stream)
            if stream is not None and self.device.type == "cuda"
            else _NullContext()
        )
        with ctx:
            for layer in range(self.num_layers):
                key_cache, value_cache = self.gpu_cache[layer]
                for src, dsts in src_to_dsts.items():
                    for dst in dsts:
                        key_cache[dst].copy_(key_cache[src], non_blocking=True)
                        value_cache[dst].copy_(value_cache[src], non_blocking=True)

    def _move(
        self,
        src_to_dst: Dict[int, int],
        src_caches: List[KVCacheTensor],
        dst_caches: List[KVCacheTensor],
        stream: Optional[torch.cuda.Stream],
    ) -> None:
        ctx = (
            torch.cuda.stream(stream)
            if stream is not None and self.device.type == "cuda"
            else _NullContext()
        )
        with ctx:
            for layer in range(self.num_layers):
                src_key, src_val = src_caches[layer]
                dst_key, dst_val = dst_caches[layer]
                for src, dst in src_to_dst.items():
                    dst_key[dst].copy_(src_key[src], non_blocking=True)
                    dst_val[dst].copy_(src_val[src], non_blocking=True)

    # ------------------------------------------------------------------
    # Sizing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def get_cache_block_size(config: KVCacheConfig) -> int:
        """Bytes consumed by a single physical block, across all layers."""
        return config.bytes_per_block()

    @staticmethod
    def get_num_gpu_blocks(config: KVCacheConfig, available_memory_gb: float) -> int:
        """How many physical blocks fit in ``available_memory_gb`` GiB.

        Floor-rounded; the engine always reports the actual count it
        receives so the rest of the system stays consistent.
        """
        if available_memory_gb <= 0:
            return 0
        bytes_per_block = CacheEngine.get_cache_block_size(config)
        if bytes_per_block == 0:
            return 0
        budget = config.gpu_memory_utilization * available_memory_gb * (1024 ** 3)
        return max(0, math.floor(budget / bytes_per_block))

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def gpu_memory_bytes(self) -> int:
        return self.num_gpu_blocks * self.config.bytes_per_block()

    def cpu_memory_bytes(self) -> int:
        return self.num_cpu_blocks * self.config.bytes_per_block()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"CacheEngine(gpu_blocks={self.num_gpu_blocks}, "
            f"cpu_blocks={self.num_cpu_blocks}, layers={self.num_layers}, "
            f"dtype={self.dtype})"
        )


class _NullContext:
    """A no-op context manager used when no CUDA stream is supplied."""

    def __enter__(self) -> "_NullContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: D401
        return None
