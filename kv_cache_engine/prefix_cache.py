"""Prefix cache built on top of :class:`RadixTree`.

The :class:`PrefixCache` exposes a thin API around the radix tree that
the scheduler uses to (a) discover that an incoming sequence's prompt
shares a prefix with an already-cached one, (b) install the KV blocks
of newly-prefilled sequences, and (c) evict LRU blocks when the
allocator is under pressure.
"""

from __future__ import annotations

import logging
import threading
from typing import List, Tuple

from .radix_tree import RadixTree

logger = logging.getLogger(__name__)


class PrefixCache:
    """Shared-prefix KV-block index.

    All operations take and release a single :class:`threading.Lock`,
    so the cache may be queried concurrently from a request-admission
    thread and a model-execution thread.
    """

    def __init__(self, block_size: int, enabled: bool = True) -> None:
        self.block_size = block_size
        self.enabled = enabled
        self._tree = RadixTree(block_size=block_size)
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._lookups = 0
        self._matched_tokens = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def match_prefix(self, token_ids: List[int]) -> Tuple[int, List[int]]:
        """Look up the longest cached prefix of ``token_ids``.

        Returns:
            A pair ``(num_matched_tokens, matched_block_ids)`` where
            ``num_matched_tokens`` is always a multiple of
            ``block_size`` (so only fully-cached blocks are returned).
        """
        if not self.enabled or not token_ids:
            self._misses += 1
            self._lookups += 1
            return 0, []
        with self._lock:
            self._lookups += 1
            matched_tokens, matched_blocks = self._tree.match(token_ids)
            self._matched_tokens += matched_tokens
            if matched_tokens > 0:
                self._hits += 1
            else:
                self._misses += 1
            return matched_tokens, matched_blocks

    def insert(self, token_ids: List[int], block_ids: List[int]) -> None:
        """Index a fully-populated KV block sequence into the cache.

        ``token_ids`` is truncated to the nearest multiple of
        ``block_size`` before insertion so callers may pass the raw
        sequence without worrying about alignment.
        """
        if not self.enabled or not block_ids:
            return
        aligned_len = len(block_ids) * self.block_size
        if len(token_ids) < aligned_len:
            raise ValueError(
                f"insert: not enough tokens ({len(token_ids)}) for "
                f"{len(block_ids)} blocks at block_size={self.block_size}"
            )
        aligned_tokens = token_ids[:aligned_len]
        with self._lock:
            self._tree.insert(aligned_tokens, block_ids)

    def evict_lru(self, num_blocks: int) -> List[int]:
        """Evict at most ``num_blocks`` blocks and return their IDs."""
        if not self.enabled:
            return []
        with self._lock:
            return self._tree.evict_lru(num_blocks)

    def acquire(self, token_ids: List[int]) -> None:
        """Pin every cached block touched by ``token_ids`` against eviction."""
        if not self.enabled:
            return
        with self._lock:
            self._tree.acquire(token_ids)

    def release(self, token_ids: List[int]) -> None:
        """Unpin previously acquired blocks."""
        if not self.enabled:
            return
        with self._lock:
            self._tree.release(token_ids)

    def get_cached_block_ids(self, token_ids: List[int]) -> List[int]:
        """Convenience: return only the block id list for a match."""
        _, block_ids = self.match_prefix(token_ids)
        return block_ids

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    @property
    def hit_rate(self) -> float:
        return self._hits / self._lookups if self._lookups else 0.0

    @property
    def num_lookups(self) -> int:
        return self._lookups

    @property
    def num_blocks_cached(self) -> int:
        with self._lock:
            return len(self._tree.all_block_ids())

    def reset_stats(self) -> None:
        self._hits = 0
        self._misses = 0
        self._lookups = 0
        self._matched_tokens = 0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"PrefixCache(enabled={self.enabled}, "
            f"lookups={self._lookups}, hit_rate={self.hit_rate:.3f})"
        )
