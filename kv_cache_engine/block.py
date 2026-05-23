"""Core block primitives.

A :class:`PhysicalBlock` is the atomic unit of GPU memory managed by the
engine - it owns ``block_size`` token slots and corresponds 1:1 with a
"page frame" in the operating-system analogy.  A :class:`LogicalBlock` is
a per-sequence handle that knows how many tokens have been filled and
which physical block backs the storage.
"""

from __future__ import annotations

import enum
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# Sentinel block_id meaning "no physical block assigned".  Useful when
# constructing logical blocks before the allocator has been asked.
INVALID_BLOCK_ID: int = -1


class BlockStatus(str, enum.Enum):
    """Lifecycle states for a physical block."""

    FREE = "free"
    ALLOCATED = "allocated"
    SHARED_PREFIX = "shared_prefix"
    SWAPPED = "swapped"


class BlockDevice(str, enum.Enum):
    """Where a block currently lives."""

    GPU = "gpu"
    CPU = "cpu"


@dataclass
class PhysicalBlock:
    """A page-frame of KV-cache memory.

    Instances are owned by exactly one :class:`~kv_cache_engine.allocator.BlockAllocator`
    instance.  The allocator increments :attr:`ref_count` whenever a new
    holder (a :class:`~kv_cache_engine.block_table.BlockTable` or a
    :class:`~kv_cache_engine.prefix_cache.PrefixCache` entry) takes a
    reference, and decrements it when the holder releases the block.
    Once the count reaches zero the block is pushed back onto the
    allocator's free list.

    Attributes:
        block_id: Stable integer identifier in ``[0, num_blocks)``; used
            as the index into the physical KV-cache tensors.
        device: ``GPU`` or ``CPU``.  CPU blocks are used as swap targets.
        ref_count: Number of holders that have a reference to this block.
            Zero means the block is in the free list.
        last_accessed: Wall-clock timestamp of the most recent use.  Used
            for LRU eviction in the prefix cache.
        status: Coarse lifecycle state for diagnostics.
        token_hash: Optional hash of the tokens stored in this block,
            used as the lookup key for the prefix cache.
    """

    block_id: int
    device: BlockDevice = BlockDevice.GPU
    ref_count: int = 0
    last_accessed: float = field(default_factory=time.monotonic)
    status: BlockStatus = BlockStatus.FREE
    token_hash: Optional[int] = None

    def incref(self) -> None:
        """Increment the reference count and touch the LRU timestamp."""
        self.ref_count += 1
        self.last_accessed = time.monotonic()
        if self.status == BlockStatus.FREE:
            self.status = BlockStatus.ALLOCATED

    def decref(self) -> int:
        """Decrement and return the new reference count.

        Raises:
            ValueError: if the block is already at zero references.
        """
        if self.ref_count <= 0:
            raise ValueError(
                f"PhysicalBlock(block_id={self.block_id}) decref below zero"
            )
        self.ref_count -= 1
        if self.ref_count == 0:
            self.status = BlockStatus.FREE
        return self.ref_count

    @property
    def is_on_gpu(self) -> bool:
        return self.device == BlockDevice.GPU

    @property
    def is_free(self) -> bool:
        return self.ref_count == 0

    @property
    def is_shared(self) -> bool:
        """True if more than one holder currently references this block."""
        return self.ref_count > 1

    def touch(self) -> None:
        """Update the LRU timestamp without changing the ref count."""
        self.last_accessed = time.monotonic()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"PhysicalBlock(id={self.block_id}, dev={self.device.value}, "
            f"refs={self.ref_count}, status={self.status.value})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PhysicalBlock):
            return NotImplemented
        return self.block_id == other.block_id and self.device == other.device

    def __hash__(self) -> int:
        return hash((self.block_id, self.device))


@dataclass
class LogicalBlock:
    """A per-sequence view onto a physical block.

    Logical blocks form the "virtual address space" for a sequence: an
    ordered list of them is the sequence's :class:`BlockTable`.  Each
    logical block tracks how many of its ``block_size`` slots have been
    written to.

    Attributes:
        logical_index: Position of this block within the owning
            sequence's block table (0, 1, 2, ...).
        block_size: Token capacity of the backing physical block.
        physical_block: The physical block that currently backs this
            logical block.  Replaced wholesale on a copy-on-write event.
        num_filled_tokens: Number of slots actually populated with KV
            data; must satisfy ``0 <= num_filled_tokens <= block_size``.
    """

    logical_index: int
    block_size: int
    physical_block: PhysicalBlock
    num_filled_tokens: int = 0

    @property
    def num_empty_slots(self) -> int:
        return self.block_size - self.num_filled_tokens

    @property
    def is_full(self) -> bool:
        return self.num_filled_tokens >= self.block_size

    @property
    def is_empty(self) -> bool:
        return self.num_filled_tokens == 0

    @property
    def physical_block_id(self) -> int:
        return self.physical_block.block_id

    def append_tokens(self, num_tokens: int) -> int:
        """Mark ``num_tokens`` additional slots as filled.

        Returns the number of tokens actually appended (which may be less
        than ``num_tokens`` if the block did not have enough room).
        """
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        appended = min(num_tokens, self.num_empty_slots)
        self.num_filled_tokens += appended
        return appended

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"LogicalBlock(idx={self.logical_index}, "
            f"phys={self.physical_block.block_id}, "
            f"filled={self.num_filled_tokens}/{self.block_size})"
        )
