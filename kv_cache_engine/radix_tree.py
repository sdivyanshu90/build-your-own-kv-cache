"""Block-aligned radix tree backing the prefix cache.

Keys are sequences of token IDs whose lengths are a multiple of
``block_size``; values are the physical KV block IDs that hold those
tokens.  Children of any node are keyed by the *first block* (a
``Tuple[int, ...]`` of length ``block_size``), which keeps the tree
strictly block-aligned -- two keys that diverge inside a block become
separate children with no edge split required.

Public operations -- all amortised O(k) in the query length k:

* ``match(tokens)`` -- walk as far as the key matches; return the
  matched block IDs.
* ``insert(tokens, block_ids)`` -- splice a key into the tree; on
  partial overlap we split the existing edge at the first block of
  divergence.
* ``acquire`` / ``release`` -- ref count the path so live sequences
  pin their blocks against eviction.
* ``evict_lru(n)`` -- pop up to ``n`` blocks from the least-recently-used
  leaves whose ref count is zero.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


BlockKey = Tuple[int, ...]


@dataclass
class RadixTreeNode:
    """One node in the radix tree.

    Attributes:
        token_ids: Concatenation of every block stored on the edge into
            this node.  ``len(token_ids)`` is always a multiple of the
            tree's block size.
        physical_block_ids: One block id per ``block_size``-chunk of
            ``token_ids``.
        children: Map from the first block of an outgoing edge (a
            ``Tuple[int, ...]`` of length ``block_size``) to the child
            node it leads to.
        ref_count: Number of live sequences currently referencing the
            blocks attached to this node.  Nodes with ``ref_count > 0``
            cannot be evicted.
        last_accessed: LRU timestamp.
        parent: Back-pointer used during eviction.
    """

    token_ids: List[int] = field(default_factory=list)
    physical_block_ids: List[int] = field(default_factory=list)
    children: Dict[BlockKey, "RadixTreeNode"] = field(default_factory=dict)
    ref_count: int = 0
    last_accessed: float = field(default_factory=time.monotonic)
    parent: Optional["RadixTreeNode"] = field(default=None, repr=False)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def num_blocks(self) -> int:
        return len(self.physical_block_ids)

    def touch(self) -> None:
        self.last_accessed = time.monotonic()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        head = self.token_ids[:5]
        return (
            f"RadixTreeNode(tokens={head}{'...' if len(self.token_ids) > 5 else ''}, "
            f"blocks={self.physical_block_ids}, refs={self.ref_count})"
        )


class RadixTree:
    """Token-keyed, block-aligned radix tree for prefix-cache lookups."""

    def __init__(self, block_size: int) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.block_size = block_size
        self.root = RadixTreeNode()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _block_at(self, tokens: List[int], block_offset: int) -> BlockKey:
        start = block_offset * self.block_size
        end = start + self.block_size
        return tuple(tokens[start:end])

    def _common_block_prefix(
        self, edge: List[int], query: List[int], q_start: int
    ) -> int:
        """Return how many full blocks of the edge match the query."""
        edge_blocks = len(edge) // self.block_size
        max_query_blocks = (len(query) - q_start) // self.block_size
        limit = min(edge_blocks, max_query_blocks)
        matched = 0
        for b in range(limit):
            e_start = b * self.block_size
            q_off = q_start + e_start
            if edge[e_start : e_start + self.block_size] != query[q_off : q_off + self.block_size]:
                break
            matched += 1
        return matched

    # ------------------------------------------------------------------
    # Match
    # ------------------------------------------------------------------
    def match(self, token_ids: List[int]) -> Tuple[int, List[int]]:
        """Return ``(num_matched_tokens, matched_block_ids)`` for ``token_ids``.

        Only whole-block matches are returned.
        """
        node = self.root
        node.touch()
        cursor = 0
        matched_blocks: List[int] = []
        while cursor + self.block_size <= len(token_ids):
            key = self._block_at(token_ids, cursor // self.block_size)
            child = node.children.get(key)
            if child is None:
                break
            matched = self._common_block_prefix(
                child.token_ids, token_ids, cursor
            )
            if matched == 0:
                break
            matched_blocks.extend(child.physical_block_ids[:matched])
            cursor += matched * self.block_size
            if matched < child.num_blocks:
                # Partial edge match -- can't descend.
                break
            child.touch()
            node = child
        return cursor, matched_blocks

    # ------------------------------------------------------------------
    # Insert
    # ------------------------------------------------------------------
    def insert(self, token_ids: List[int], block_ids: List[int]) -> None:
        """Insert ``token_ids`` with their backing ``block_ids``.

        ``len(token_ids)`` must equal ``len(block_ids) * block_size``.
        Re-inserting an existing key is a no-op.
        """
        if len(token_ids) != len(block_ids) * self.block_size:
            raise ValueError(
                f"insert expects len(token_ids) == len(block_ids) * block_size; "
                f"got {len(token_ids)} tokens vs {len(block_ids)} blocks "
                f"and block_size={self.block_size}"
            )
        if not token_ids:
            return

        node = self.root
        cursor = 0
        block_cursor = 0
        while cursor < len(token_ids):
            key = self._block_at(token_ids, cursor // self.block_size)
            child = node.children.get(key)
            if child is None:
                # New leaf -- absorb the remainder of the path here.
                remaining_tokens = token_ids[cursor:]
                remaining_blocks = block_ids[block_cursor:]
                new_node = RadixTreeNode(
                    token_ids=list(remaining_tokens),
                    physical_block_ids=list(remaining_blocks),
                    parent=node,
                )
                node.children[key] = new_node
                return

            matched = self._common_block_prefix(
                child.token_ids, token_ids, cursor
            )
            if matched == child.num_blocks:
                # Whole edge matched; descend.
                node = child
                cursor += matched * self.block_size
                block_cursor += matched
                continue

            if matched == 0:
                # First-block keys agree but the child's first block
                # tokens diverge from ours -- this shouldn't happen
                # because the key is exactly the first block.
                # Defensive: replace as a sibling.
                raise RuntimeError(
                    "Radix tree consistency error: child indexed by a "
                    "block key that does not begin with that block."
                )

            # Split the edge at ``matched`` full blocks.
            split_tokens = matched * self.block_size
            mid_token_ids = child.token_ids[:split_tokens]
            mid_block_ids = child.physical_block_ids[:matched]
            new_child_token_ids = child.token_ids[split_tokens:]
            new_child_block_ids = child.physical_block_ids[matched:]

            mid = RadixTreeNode(
                token_ids=mid_token_ids,
                physical_block_ids=mid_block_ids,
                parent=node,
            )
            child.token_ids = new_child_token_ids
            child.physical_block_ids = new_child_block_ids
            child.parent = mid
            mid.children[self._block_at(new_child_token_ids, 0)] = child
            node.children[key] = mid

            # Attach the remaining tail of this insert as another child of mid.
            remaining_tokens = token_ids[cursor + split_tokens :]
            remaining_blocks = block_ids[block_cursor + matched :]
            if remaining_tokens:
                tail_key = tuple(remaining_tokens[: self.block_size])
                # If the tail also collides with another existing child
                # at mid we must descend rather than overwrite -- but at
                # this point mid has only one child (the split-out
                # original) so a tail key collision means we just
                # descend through that child.
                if tail_key in mid.children:
                    # This shouldn't actually happen since mid was just
                    # created with exactly one child keyed by
                    # new_child_token_ids' first block.  If our tail's
                    # first block equals that, we've duplicated the
                    # original child's first block -- which can only
                    # happen if matched == 0, which we already handled.
                    raise RuntimeError("Radix tree split produced ambiguous tail")
                new_node = RadixTreeNode(
                    token_ids=list(remaining_tokens),
                    physical_block_ids=list(remaining_blocks),
                    parent=mid,
                )
                mid.children[tail_key] = new_node
            return

    # ------------------------------------------------------------------
    # Reference counting
    # ------------------------------------------------------------------
    def acquire(self, token_ids: List[int]) -> None:
        node = self.root
        cursor = 0
        while cursor + self.block_size <= len(token_ids):
            key = self._block_at(token_ids, cursor // self.block_size)
            child = node.children.get(key)
            if child is None:
                return
            matched = self._common_block_prefix(child.token_ids, token_ids, cursor)
            if matched < child.num_blocks:
                return
            child.ref_count += 1
            child.touch()
            node = child
            cursor += matched * self.block_size

    def release(self, token_ids: List[int]) -> None:
        node = self.root
        cursor = 0
        while cursor + self.block_size <= len(token_ids):
            key = self._block_at(token_ids, cursor // self.block_size)
            child = node.children.get(key)
            if child is None:
                return
            matched = self._common_block_prefix(child.token_ids, token_ids, cursor)
            if matched < child.num_blocks:
                return
            if child.ref_count > 0:
                child.ref_count -= 1
            node = child
            cursor += matched * self.block_size

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------
    def evict_lru(self, num_blocks: int) -> List[int]:
        """Evict at most ``num_blocks`` blocks in LRU order."""
        if num_blocks <= 0:
            return []
        candidates: List[RadixTreeNode] = []
        self._collect_leaves(self.root, candidates)
        candidates.sort(key=lambda n: n.last_accessed)

        evicted: List[int] = []
        for leaf in candidates:
            if len(evicted) >= num_blocks:
                break
            if leaf.ref_count != 0 or leaf is self.root:
                continue
            while leaf.physical_block_ids and len(evicted) < num_blocks:
                evicted.append(leaf.physical_block_ids.pop())
                del leaf.token_ids[-self.block_size :]
            if not leaf.physical_block_ids and leaf.parent is not None:
                parent = leaf.parent
                for key, child in list(parent.children.items()):
                    if child is leaf:
                        del parent.children[key]
                        break
        return evicted

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _collect_leaves(
        self, node: RadixTreeNode, out: List[RadixTreeNode]
    ) -> None:
        if node.is_leaf and node is not self.root:
            out.append(node)
            return
        for child in node.children.values():
            self._collect_leaves(child, out)

    def num_nodes(self) -> int:
        count = 0
        stack = [self.root]
        while stack:
            n = stack.pop()
            count += 1
            stack.extend(n.children.values())
        return count

    def all_block_ids(self) -> List[int]:
        out: List[int] = []
        stack = [self.root]
        while stack:
            n = stack.pop()
            out.extend(n.physical_block_ids)
            stack.extend(n.children.values())
        return out
