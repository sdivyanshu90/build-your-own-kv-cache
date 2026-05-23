"""Per-sequence block table -- the "page table" of the KV-cache engine.

A :class:`BlockTable` maps a sequence's logical token positions onto a
list of :class:`PhysicalBlock` instances handed out by a
:class:`BlockAllocator`.  It encapsulates all of the bookkeeping needed
to grow, fork and free a sequence's KV-cache footprint.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from .allocator import BlockAllocator
from .block import LogicalBlock, PhysicalBlock

logger = logging.getLogger(__name__)


class BlockTableError(RuntimeError):
    """Raised on illegal operations against a :class:`BlockTable`."""


class BlockTable:
    """The page table for a single :class:`~kv_cache_engine.sequence.Sequence`.

    The table is ordered: ``blocks[k]`` backs token positions
    ``[k * block_size, (k+1) * block_size)``.  All token-position
    arithmetic in the engine flows through this class.

    The class is *not* thread-safe; instead each sequence is expected to
    be touched by exactly one scheduler thread at a time.
    """

    def __init__(self, block_size: int, allocator: BlockAllocator) -> None:
        if block_size <= 0:
            raise BlockTableError(f"block_size must be positive, got {block_size}")
        self._block_size = block_size
        self._allocator = allocator
        self._blocks: List[LogicalBlock] = []

    # ------------------------------------------------------------------
    # Sizing helpers
    # ------------------------------------------------------------------
    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def num_blocks(self) -> int:
        return len(self._blocks)

    @property
    def num_total_slots(self) -> int:
        """Total token slots reserved by this table (filled + unfilled)."""
        return self._block_size * len(self._blocks)

    @property
    def num_filled_slots(self) -> int:
        """Number of token slots that contain real KV data."""
        if not self._blocks:
            return 0
        # All but the last block are full by construction.
        filled = (len(self._blocks) - 1) * self._block_size
        filled += self._blocks[-1].num_filled_tokens
        return filled

    def num_required_blocks(self, num_tokens: int) -> int:
        """Number of blocks needed to back ``num_tokens`` tokens."""
        if num_tokens < 0:
            raise BlockTableError(f"num_tokens must be non-negative, got {num_tokens}")
        # ceil(num_tokens / block_size); using integer arithmetic so we
        # never depend on float rounding.
        return (num_tokens + self._block_size - 1) // self._block_size

    def has_free_slots(self, num_tokens: int) -> bool:
        if not self._blocks:
            return num_tokens == 0
        return self._blocks[-1].num_empty_slots >= num_tokens

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------
    def allocate(self, num_tokens: int) -> None:
        """Reserve enough blocks to hold ``num_tokens`` tokens (initial alloc).

        This is intended for the prefill phase, where we already know how
        many tokens a sequence will start with.  All tokens are also
        marked as filled, because we are about to write them to the
        cache wholesale.
        """
        if self._blocks:
            raise BlockTableError("allocate() called on a non-empty BlockTable")
        num_blocks = self.num_required_blocks(num_tokens)
        for i in range(num_blocks):
            phys = self._allocator.allocate()
            logical = LogicalBlock(
                logical_index=i,
                block_size=self._block_size,
                physical_block=phys,
            )
            self._blocks.append(logical)
        # Mark fill counts.  All blocks except possibly the last are full.
        remaining = num_tokens
        for logical in self._blocks:
            taken = min(remaining, self._block_size)
            logical.num_filled_tokens = taken
            remaining -= taken

    def allocate_with_prefix(
        self,
        prefix_block_ids: List[int],
        num_tokens: int,
    ) -> None:
        """Initialise this table sharing the first len(prefix_block_ids) blocks.

        Each block referenced by ``prefix_block_ids`` is forked (its
        ref_count incremented) and inserted into this table marked
        ``block_size``-filled.  Any tokens beyond the prefix are
        allocated fresh.
        """
        if self._blocks:
            raise BlockTableError(
                "allocate_with_prefix() called on a non-empty BlockTable"
            )
        prefix_tokens = len(prefix_block_ids) * self._block_size
        if prefix_tokens > num_tokens:
            raise BlockTableError(
                f"prefix has {prefix_tokens} tokens but sequence only "
                f"has {num_tokens}"
            )
        for i, bid in enumerate(prefix_block_ids):
            phys = self._allocator.get_block(bid)
            self._allocator.fork(phys)
            self._blocks.append(
                LogicalBlock(
                    logical_index=i,
                    block_size=self._block_size,
                    physical_block=phys,
                    num_filled_tokens=self._block_size,
                )
            )
        remaining = num_tokens - prefix_tokens
        while remaining > 0:
            phys = self._allocator.allocate()
            taken = min(remaining, self._block_size)
            self._blocks.append(
                LogicalBlock(
                    logical_index=len(self._blocks),
                    block_size=self._block_size,
                    physical_block=phys,
                    num_filled_tokens=taken,
                )
            )
            remaining -= taken

    # ------------------------------------------------------------------
    # Per-token growth
    # ------------------------------------------------------------------
    def append_token_slots(self, num_new_tokens: int) -> List[Tuple[int, int]]:
        """Reserve slots for ``num_new_tokens`` newly produced tokens.

        Returns the (physical_block_id, offset) pair for each token, in
        the order that the tokens were appended.  This is exactly the
        information the attention kernel needs to write the new KV
        entries into the global cache tensors.

        New physical blocks are allocated lazily when the current tail
        block fills up.
        """
        if num_new_tokens < 0:
            raise BlockTableError(
                f"num_new_tokens must be non-negative, got {num_new_tokens}"
            )
        slots: List[Tuple[int, int]] = []
        remaining = num_new_tokens
        while remaining > 0:
            if not self._blocks or self._blocks[-1].is_full:
                phys = self._allocator.allocate()
                self._blocks.append(
                    LogicalBlock(
                        logical_index=len(self._blocks),
                        block_size=self._block_size,
                        physical_block=phys,
                    )
                )
            tail = self._blocks[-1]
            offset = tail.num_filled_tokens
            taken = min(remaining, tail.num_empty_slots)
            for k in range(taken):
                slots.append((tail.physical_block_id, offset + k))
            tail.append_tokens(taken)
            remaining -= taken
        return slots

    # ------------------------------------------------------------------
    # Copy-on-write
    # ------------------------------------------------------------------
    def ensure_last_block_not_shared(self) -> Optional[Tuple[int, int]]:
        """Trigger CoW on the last block if it is shared and not yet full.

        Decoding writes new KV data into the tail block.  If that block
        is currently shared (a forked beam search, a prefix-cache hit,
        ...) we must copy its contents into a fresh block before writing
        so that we do not mutate the data observed by the other holder.

        A *full* shared block needs no CoW because the next write is
        guaranteed to spill into a freshly allocated block anyway.

        Returns:
            ``None`` if no copy was needed.  Otherwise, the pair
            ``(src_block_id, dst_block_id)``.  The caller is responsible
            for actually performing the byte-copy on the GPU (via
            :meth:`CacheEngine.copy`).
        """
        if not self._blocks:
            return None
        tail = self._blocks[-1]
        if not tail.physical_block.is_shared or tail.is_full:
            return None
        old_phys = tail.physical_block
        new_phys = self._allocator.allocate()
        # Release our reference to the old (still alive elsewhere) block.
        self._allocator.free(old_phys)
        self._blocks[-1] = LogicalBlock(
            logical_index=tail.logical_index,
            block_size=self._block_size,
            physical_block=new_phys,
            num_filled_tokens=tail.num_filled_tokens,
        )
        logger.debug(
            "CoW: block %d -> %d (filled=%d)",
            old_phys.block_id,
            new_phys.block_id,
            tail.num_filled_tokens,
        )
        return (old_phys.block_id, new_phys.block_id)

    # Maintained as an alias for the spec-mandated name.
    ensure_last_block_not_full = ensure_last_block_not_shared

    # ------------------------------------------------------------------
    # Fork / free
    # ------------------------------------------------------------------
    def fork(self, new_allocator: Optional[BlockAllocator] = None) -> "BlockTable":
        """Return a new block table that shares all of this table's blocks.

        Used to spawn a sibling sequence (beam search, ``n>1`` sampling).
        Every physical block has its ref_count bumped; later writers
        will trigger CoW via :meth:`ensure_last_block_not_shared`.
        """
        allocator = new_allocator or self._allocator
        if allocator.device != self._allocator.device:
            raise BlockTableError(
                "fork() across device boundaries is not supported"
            )
        forked = BlockTable(self._block_size, allocator)
        for logical in self._blocks:
            allocator.fork(logical.physical_block)
            forked._blocks.append(
                LogicalBlock(
                    logical_index=logical.logical_index,
                    block_size=self._block_size,
                    physical_block=logical.physical_block,
                    num_filled_tokens=logical.num_filled_tokens,
                )
            )
        return forked

    def free_all(self) -> None:
        """Drop references to all blocks and return them to the pool."""
        for logical in self._blocks:
            self._allocator.free(logical.physical_block)
        self._blocks.clear()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def get_physical_block_ids(self) -> List[int]:
        return [lb.physical_block_id for lb in self._blocks]

    def get_logical_blocks(self) -> List[LogicalBlock]:
        return list(self._blocks)

    def slot_for_position(self, token_pos: int) -> Tuple[int, int]:
        """Map an absolute token position to ``(block_id, offset)``.

        Raises ``BlockTableError`` if the position is outside the
        currently reserved space.
        """
        if token_pos < 0 or token_pos >= self.num_total_slots:
            raise BlockTableError(
                f"token_pos {token_pos} out of range "
                f"[0, {self.num_total_slots})"
            )
        block_idx, offset = divmod(token_pos, self._block_size)
        return (self._blocks[block_idx].physical_block_id, offset)

    def __len__(self) -> int:
        return len(self._blocks)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BlockTable(num_blocks={len(self._blocks)}, "
            f"filled={self.num_filled_slots}/{self.num_total_slots})"
        )
