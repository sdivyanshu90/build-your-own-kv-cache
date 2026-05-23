"""Block allocators.

The :class:`BlockAllocator` owns the free list of :class:`PhysicalBlock`
objects.  It is intentionally not aware of GPU tensors -- it only hands
out integer block IDs that downstream components index into the actual
KV-cache buffers held by :class:`~kv_cache_engine.cache_engine.CacheEngine`.

Two thin subclasses, :class:`GpuBlockAllocator` and
:class:`CpuBlockAllocator`, exist purely to tag the blocks with their
device of origin so the swap path can sanity-check movements.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Deque, Dict, List, Optional

from .block import BlockDevice, BlockStatus, PhysicalBlock

logger = logging.getLogger(__name__)


class BlockAllocatorError(RuntimeError):
    """Raised on allocator misuse (double free, exhaustion, ...)."""


class BlockAllocator:
    """O(1) pool allocator for :class:`PhysicalBlock`.

    The allocator backs its free list with a :class:`collections.deque`
    so both ``allocate`` (popleft) and ``free`` (append) are O(1).  All
    public methods are protected by a :class:`threading.Lock` so the
    allocator can be safely shared between an async I/O thread and the
    scheduler thread.

    The allocator does *not* zero or otherwise initialise the memory
    associated with a block; that responsibility lives in
    :class:`~kv_cache_engine.cache_engine.CacheEngine`, which already
    pre-allocates one giant tensor per layer.
    """

    device: BlockDevice = BlockDevice.GPU

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise BlockAllocatorError(
                f"num_blocks must be positive, got {num_blocks}"
            )
        self._num_blocks = num_blocks
        self._lock = threading.Lock()
        self._blocks: Dict[int, PhysicalBlock] = {
            i: PhysicalBlock(block_id=i, device=self.device)
            for i in range(num_blocks)
        }
        self._free_list: Deque[int] = deque(range(num_blocks))
        logger.debug(
            "%s initialised with %d blocks", type(self).__name__, num_blocks
        )

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def allocate(self) -> PhysicalBlock:
        """Pop a free block from the pool and return it with ref_count=1.

        Raises:
            BlockAllocatorError: if no free blocks are available.
        """
        with self._lock:
            if not self._free_list:
                raise BlockAllocatorError(
                    f"{type(self).__name__} exhausted: 0/{self._num_blocks} free"
                )
            block_id = self._free_list.popleft()
            block = self._blocks[block_id]
            # Defensive: an allocated block must come out of the free list
            # with a zero ref count.
            if block.ref_count != 0:
                raise BlockAllocatorError(
                    f"Free list contained block {block_id} with "
                    f"ref_count={block.ref_count}"
                )
            block.incref()
            block.token_hash = None
            return block

    def free(self, block: PhysicalBlock) -> None:
        """Drop a reference to ``block``.

        If the reference count reaches zero the block is appended to the
        free list.  If the block is still shared (ref_count > 1 before
        the call) we simply decrement -- this is the symmetric
        partner to :meth:`fork`.

        Raises:
            BlockAllocatorError: if the block is not owned by this
                allocator or is already free.
        """
        with self._lock:
            self._validate_owned(block)
            new_count = block.decref()
            if new_count == 0:
                self._free_list.append(block.block_id)

    def fork(self, block: PhysicalBlock) -> PhysicalBlock:
        """Take a new reference to an already-allocated block (CoW share).

        The copy-on-write payload itself is *not* performed here -- only
        the metadata bookkeeping.  An actual byte copy is triggered later
        by :meth:`BlockTable.ensure_last_block_not_full` (or a similar
        hook) when a writer detects that ``block.is_shared``.
        """
        with self._lock:
            self._validate_owned(block)
            if block.ref_count <= 0:
                raise BlockAllocatorError(
                    f"Cannot fork free block {block.block_id}"
                )
            block.incref()
            block.status = BlockStatus.SHARED_PREFIX
            return block

    # ------------------------------------------------------------------
    # Introspection helpers (all O(1))
    # ------------------------------------------------------------------
    def get_num_free_blocks(self) -> int:
        with self._lock:
            return len(self._free_list)

    def get_num_allocated_blocks(self) -> int:
        with self._lock:
            return self._num_blocks - len(self._free_list)

    def get_all_free_block_ids(self) -> List[int]:
        """Return a snapshot of the free block IDs (for diagnostics)."""
        with self._lock:
            return list(self._free_list)

    @property
    def num_total_blocks(self) -> int:
        return self._num_blocks

    def get_block(self, block_id: int) -> PhysicalBlock:
        """Look up a block by id without changing its reference count."""
        try:
            return self._blocks[block_id]
        except KeyError as e:
            raise BlockAllocatorError(
                f"block_id {block_id} not owned by {type(self).__name__}"
            ) from e

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _validate_owned(self, block: PhysicalBlock) -> None:
        if block.block_id not in self._blocks:
            raise BlockAllocatorError(
                f"block_id {block.block_id} not owned by {type(self).__name__}"
            )
        if block.device != self.device:
            raise BlockAllocatorError(
                f"block_id {block.block_id} is on {block.device}, "
                f"not {self.device}"
            )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"{type(self).__name__}(total={self._num_blocks}, "
            f"free={self.get_num_free_blocks()})"
        )


class GpuBlockAllocator(BlockAllocator):
    """Allocator for blocks that live in GPU memory."""

    device = BlockDevice.GPU


class CpuBlockAllocator(BlockAllocator):
    """Allocator for blocks that live in CPU (swap) memory."""

    device = BlockDevice.CPU
