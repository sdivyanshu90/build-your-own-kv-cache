"""Continuous-batching scheduler.

The :class:`Scheduler` is the brain of the engine.  Every step it:

1.  Drains finished sequences and returns their blocks to the
    allocator (and to the prefix cache).
2.  Tries to admit new prefill sequences from the WAITING queue,
    looking up cached prefixes and forking blocks where possible.
3.  Tries to bring back previously SWAPPED sequences from the CPU pool.
4.  For every RUNNING sequence, reserves one more block slot for the
    next decoded token.  If memory pressure prevents that, the lowest-
    priority running sequence is preempted (swapped out or marked for
    recompute) until pressure is relieved.

The output of a step is a :class:`SchedulerOutput` describing exactly
which blocks need to move (swap-in, swap-out, copy-on-write) and which
:class:`SequenceGroupMetadata` records the worker should execute.
"""

from __future__ import annotations

import enum
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from .allocator import (
    BlockAllocatorError,
    CpuBlockAllocator,
    GpuBlockAllocator,
)
from .block_table import BlockTable
from .config import KVCacheConfig
from .prefix_cache import PrefixCache
from .sequence import (
    PreemptionMode,
    Sequence,
    SequenceGroup,
    SequenceGroupMetadata,
    SequenceStatus,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------


class AllocStatus(str, enum.Enum):
    """Outcome of :meth:`Scheduler._can_allocate`."""

    OK = "ok"
    LATER = "later"     # not now, but might fit after preemption
    NEVER = "never"     # too big to ever fit


@dataclass
class SchedulerOutput:
    """Everything the worker needs to execute one model step."""

    scheduled_seq_groups: List[SequenceGroupMetadata] = field(default_factory=list)
    blocks_to_swap_in: Dict[int, int] = field(default_factory=dict)
    blocks_to_swap_out: Dict[int, int] = field(default_factory=dict)
    blocks_to_copy: Dict[int, List[int]] = field(default_factory=dict)
    num_prefill_groups: int = 0
    num_decode_groups: int = 0
    ignored_seq_groups: List[SequenceGroup] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return (
            not self.scheduled_seq_groups
            and not self.blocks_to_swap_in
            and not self.blocks_to_swap_out
            and not self.blocks_to_copy
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SchedulerOutput(n_groups={len(self.scheduled_seq_groups)}, "
            f"prefill={self.num_prefill_groups}, decode={self.num_decode_groups}, "
            f"swap_in={len(self.blocks_to_swap_in)}, "
            f"swap_out={len(self.blocks_to_swap_out)}, "
            f"copy={sum(len(v) for v in self.blocks_to_copy.values())})"
        )


class SchedulerError(RuntimeError):
    """Raised on invariant violations inside the scheduler."""


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class Scheduler:
    """First-come-first-served, swap-aware, continuous-batching scheduler."""

    def __init__(
        self,
        config: KVCacheConfig,
        gpu_allocator: Optional[GpuBlockAllocator] = None,
        cpu_allocator: Optional[CpuBlockAllocator] = None,
        prefix_cache: Optional[PrefixCache] = None,
    ) -> None:
        self.config = config
        self.gpu_allocator = gpu_allocator or GpuBlockAllocator(
            num_blocks=config.max_num_blocks
        )
        self.cpu_allocator = cpu_allocator or (
            CpuBlockAllocator(num_blocks=config.num_cpu_blocks)
            if config.num_cpu_blocks > 0
            else None
        )
        self.prefix_cache = prefix_cache or PrefixCache(
            block_size=config.block_size,
            enabled=config.enable_prefix_caching,
        )

        # Queues
        self.waiting: Deque[SequenceGroup] = deque()
        self.running: Deque[SequenceGroup] = deque()
        self.swapped: Deque[SequenceGroup] = deque()

        # Bookkeeping
        self._gpu_block_to_cpu: Dict[int, int] = {}  # gpu_id -> cpu_id (for swap-out)
        self._cpu_block_owner: Dict[int, int] = {}   # cpu_id -> seq_id
        self._preempted_for_recompute: List[int] = []

        # Tunables
        watermark_blocks = max(1, int(self.gpu_allocator.num_total_blocks
                                       * config.watermark))
        self.watermark_blocks = watermark_blocks

    # ------------------------------------------------------------------
    # Request admission
    # ------------------------------------------------------------------
    def add_seq_group(self, seq_group: SequenceGroup) -> None:
        """Queue a new sequence group for scheduling."""
        for seq in seq_group:
            if seq.status != SequenceStatus.WAITING:
                raise SchedulerError(
                    f"add_seq_group: seq {seq.seq_id} is in {seq.status}, "
                    f"expected WAITING"
                )
        self.waiting.append(seq_group)
        logger.debug(
            "Admitted request %s (%d sequences)",
            seq_group.request_id, len(seq_group),
        )

    def abort_seq_group(self, request_id: str) -> None:
        """Drop a request from any queue and free its blocks."""
        for queue in (self.waiting, self.running, self.swapped):
            for sg in list(queue):
                if sg.request_id == request_id:
                    queue.remove(sg)
                    for seq in sg:
                        if not seq.is_finished:
                            seq.finish("aborted", SequenceStatus.FINISHED_ABORTED)
                        self.free_seq(seq)
                    return

    # ------------------------------------------------------------------
    # Block-availability checks
    # ------------------------------------------------------------------
    def _num_free_gpu_blocks(self) -> int:
        return self.gpu_allocator.get_num_free_blocks()

    def _can_allocate(self, seq_group: SequenceGroup) -> AllocStatus:
        """Decide whether ``seq_group`` can be prefilled right now."""
        # Use one representative sequence -- all sequences in a group
        # share the same prompt and therefore the same prefill cost.
        seq = next(iter(seq_group))
        num_required = self._num_required_blocks_for_prefill(seq)
        total = self.gpu_allocator.num_total_blocks
        free = self._num_free_gpu_blocks()

        # If the request alone exceeds the entire pool we can never run
        # it on the current configuration.
        if num_required + self.watermark_blocks > total:
            return AllocStatus.NEVER

        if num_required + self.watermark_blocks <= free:
            return AllocStatus.OK
        return AllocStatus.LATER

    def _num_required_blocks_for_prefill(self, seq: Sequence) -> int:
        prompt_len = seq.get_prompt_len()
        # Per sequence -- block sharing kicks in via the prefix cache
        # path so we only need to count "new" blocks here.
        cached_tokens, _ = self.prefix_cache.match_prefix(seq.prompt_token_ids)
        # match_prefix is side-effect-light; we account for the
        # observation here so the stats stay accurate.
        if cached_tokens > prompt_len:
            cached_tokens = prompt_len
        new_tokens = prompt_len - cached_tokens
        bs = self.config.block_size
        return (new_tokens + bs - 1) // bs

    def _can_append_slot(self, seq_group: SequenceGroup) -> bool:
        """Is there room to grow every running sequence by one token?"""
        # Each running seq needs (worst case) a brand-new block if its
        # tail block is exactly full, plus one block per shared tail
        # for the CoW copy.
        budget = 0
        for seq in seq_group.get_seqs(SequenceStatus.RUNNING):
            tail = seq.block_table.get_logical_blocks()[-1] if seq.block_table.num_blocks else None
            if tail is None or tail.is_full:
                budget += 1
            if tail is not None and tail.physical_block.is_shared:
                budget += 1
        return self._num_free_gpu_blocks() >= budget

    # ------------------------------------------------------------------
    # The main loop
    # ------------------------------------------------------------------
    def schedule(self) -> SchedulerOutput:
        """Perform one scheduling step and return its plan."""
        self.free_finished_seq_groups()
        output = SchedulerOutput()

        # 1.  Try to bring SWAPPED sequences back to GPU.
        self._schedule_swapped(output)
        # 2.  Continue running existing decode sequences, preempting if needed.
        self._schedule_running(output)
        # 3.  Admit waiting sequences (prefill) into the free slots.
        self._schedule_prefills(output)

        output.num_prefill_groups = sum(
            1 for m in output.scheduled_seq_groups if m.is_prompt
        )
        output.num_decode_groups = (
            len(output.scheduled_seq_groups) - output.num_prefill_groups
        )
        return output

    # ------------------------------------------------------------------
    # Phase: prefill admission
    # ------------------------------------------------------------------
    def _schedule_prefills(self, output: SchedulerOutput) -> None:
        # Don't admit if we already have too many running seqs.
        scheduled_now = len(output.scheduled_seq_groups)
        while self.waiting and scheduled_now < self.config.max_num_seqs:
            sg = self.waiting[0]
            status = self._can_allocate(sg)
            if status == AllocStatus.NEVER:
                logger.warning(
                    "Request %s exceeds the cache capacity; "
                    "dropping with status FINISHED_IGNORED",
                    sg.request_id,
                )
                output.ignored_seq_groups.append(sg)
                for seq in sg:
                    seq.finish("too_large", SequenceStatus.FINISHED_IGNORED)
                self.waiting.popleft()
                continue
            if status == AllocStatus.LATER:
                break

            self.waiting.popleft()
            self._allocate_and_set_running(sg)
            self.running.append(sg)
            output.scheduled_seq_groups.append(self._make_metadata(sg, is_prompt=True))
            scheduled_now += 1

    def _allocate_and_set_running(self, seq_group: SequenceGroup) -> None:
        """Allocate KV blocks for every sequence in ``seq_group``.

        For ``n>1`` we allocate a single prompt block table and fork it
        for every additional sequence -- this is what makes parallel
        sampling and beam search cheap, because the prompt KV is
        materialised exactly once.
        """
        prompt = next(iter(seq_group)).prompt_token_ids
        _, cached_blocks = self.prefix_cache.match_prefix(prompt)
        # Cached blocks may have been freed since they were indexed
        # (the reference build does not pin them).  Trim the prefix at
        # the first dead block so we never try to fork an unowned slot.
        usable_blocks: List[int] = []
        for bid in cached_blocks:
            if self.gpu_allocator.get_block(bid).ref_count > 0:
                usable_blocks.append(bid)
            else:
                break

        prompt_len = len(prompt)
        seqs = list(seq_group)
        # First sequence: actually allocate.
        first = seqs[0]
        bt0 = BlockTable(self.config.block_size, self.gpu_allocator)
        try:
            if usable_blocks:
                bt0.allocate_with_prefix(usable_blocks, prompt_len)
            else:
                bt0.allocate(prompt_len)
        except BlockAllocatorError as e:
            raise SchedulerError(
                f"unexpected allocator exhaustion during prefill "
                f"of seq {first.seq_id}"
            ) from e
        first.block_table = bt0
        first.status = SequenceStatus.RUNNING
        first.num_prompt_tokens_processed = prompt_len

        # Remaining sequences: fork the first one's table.  This
        # increments every physical block's ref_count -- copy-on-write
        # will fan out when the first decoded token is appended.
        for seq in seqs[1:]:
            seq.block_table = bt0.fork()
            seq.status = SequenceStatus.RUNNING
            seq.num_prompt_tokens_processed = prompt_len

        # Index the freshly populated blocks so future requests can
        # share their prefix.
        if self.prefix_cache.enabled:
            block_ids = bt0.get_physical_block_ids()
            num_full = prompt_len // self.config.block_size
            if num_full > 0:
                aligned_tokens = prompt[: num_full * self.config.block_size]
                self.prefix_cache.insert(aligned_tokens, block_ids[:num_full])

    # ------------------------------------------------------------------
    # Phase: continue running decodes
    # ------------------------------------------------------------------
    def _schedule_running(self, output: SchedulerOutput) -> None:
        new_running: Deque[SequenceGroup] = deque()
        while self.running:
            sg = self.running.popleft()
            # Drop already-finished groups.
            if sg.is_finished():
                self._free_seq_group(sg)
                continue

            # Try to make room for every still-running seq in this group.
            while not self._can_append_slot(sg):
                # Preempt the lowest-priority (newest arrival) running group.
                victim = self._pick_victim(new_running, exclude=sg)
                if victim is None:
                    # Nothing left to preempt; preempt this group itself.
                    self._preempt(sg, output)
                    break
                self._preempt(victim, output)
            else:
                # We have room; reserve one slot per running seq.
                for seq in sg.get_seqs(SequenceStatus.RUNNING):
                    self._append_slot_for_decode(seq, output)
                new_running.append(sg)
                output.scheduled_seq_groups.append(
                    self._make_metadata(sg, is_prompt=False)
                )
                continue
            # If we hit the break, sg has been swapped/recomputed.

        self.running = new_running

    def _append_slot_for_decode(
        self, seq: Sequence, output: SchedulerOutput
    ) -> None:
        cow = seq.block_table.ensure_last_block_not_shared()
        if cow is not None:
            src, dst = cow
            output.blocks_to_copy.setdefault(src, []).append(dst)
        # Reserve the (block_id, offset) for the *next* token.  Note we
        # do NOT actually mark it as filled here -- the worker only fills
        # the slot once it has the decoded token.  The block, however,
        # must exist so that the attention kernel can read+write.
        # We use append_token_slots(1) and then immediately roll back
        # the fill count so the slot is reserved but logically empty.
        slots = seq.block_table.append_token_slots(1)
        if not slots:
            raise SchedulerError("append_token_slots returned no slot")
        last = seq.block_table.get_logical_blocks()[-1]
        last.num_filled_tokens -= 1  # roll back; worker will re-add

    def _pick_victim(
        self,
        already_kept: Deque[SequenceGroup],
        exclude: SequenceGroup,
    ) -> Optional[SequenceGroup]:
        """Pick the youngest running group as a preemption victim.

        We prefer victims from the not-yet-rescheduled tail of the
        running queue because they are the most recent arrivals; this
        preserves FCFS ordering.
        """
        if self.running:
            return self.running.pop()  # newest tail
        # Otherwise pull from things we already decided to keep.
        # (We won't preempt ``exclude`` itself.)
        for candidate in list(already_kept):
            if candidate is not exclude:
                already_kept.remove(candidate)
                return candidate
        return None

    # ------------------------------------------------------------------
    # Phase: bring back swapped groups
    # ------------------------------------------------------------------
    def _schedule_swapped(self, output: SchedulerOutput) -> None:
        new_swapped: Deque[SequenceGroup] = deque()
        while self.swapped:
            sg = self.swapped[0]
            num_required = sum(
                seq.block_table.num_blocks
                for seq in sg.get_seqs(SequenceStatus.SWAPPED)
            )
            if num_required + self.watermark_blocks > self._num_free_gpu_blocks():
                break
            sg = self.swapped.popleft()
            self._swap_in(sg, output)
            self.running.append(sg)
        # Anything left stays SWAPPED.
        for sg in self.swapped:
            new_swapped.append(sg)
        self.swapped = new_swapped

    # ------------------------------------------------------------------
    # Preemption helpers
    # ------------------------------------------------------------------
    def _preempt(
        self,
        seq_group: SequenceGroup,
        output: SchedulerOutput,
    ) -> PreemptionMode:
        """Preempt ``seq_group``.

        We prefer SWAP when CPU swap space is configured *and* the
        group has more than one block (otherwise recompute is strictly
        cheaper).
        """
        seqs = seq_group.get_seqs(SequenceStatus.RUNNING)
        large_enough = any(seq.block_table.num_blocks > 1 for seq in seqs)
        if self.cpu_allocator is not None and large_enough:
            self._swap_out(seq_group, output)
            self.swapped.append(seq_group)
            return PreemptionMode.SWAP
        # Recompute: drop blocks and re-queue as WAITING.
        for seq in seqs:
            seq.status = SequenceStatus.WAITING
            seq.num_prompt_tokens_processed = 0
            seq.block_table.free_all()
        self.waiting.appendleft(seq_group)
        return PreemptionMode.RECOMPUTE

    def _swap_out(
        self,
        seq_group: SequenceGroup,
        output: SchedulerOutput,
    ) -> None:
        if self.cpu_allocator is None:
            raise SchedulerError("swap_out without a CPU allocator")
        for seq in seq_group.get_seqs(SequenceStatus.RUNNING):
            new_table = BlockTable(self.config.block_size, self.cpu_allocator)
            for old_block in seq.block_table.get_logical_blocks():
                cpu_phys = self.cpu_allocator.allocate()
                new_table._blocks.append(
                    type(old_block)(
                        logical_index=old_block.logical_index,
                        block_size=self.config.block_size,
                        physical_block=cpu_phys,
                        num_filled_tokens=old_block.num_filled_tokens,
                    )
                )
                output.blocks_to_swap_out[old_block.physical_block_id] = cpu_phys.block_id
                self._cpu_block_owner[cpu_phys.block_id] = seq.seq_id
            seq.block_table.free_all()
            seq.block_table = new_table
            seq.status = SequenceStatus.SWAPPED

    def _swap_in(
        self,
        seq_group: SequenceGroup,
        output: SchedulerOutput,
    ) -> None:
        for seq in seq_group.get_seqs(SequenceStatus.SWAPPED):
            new_table = BlockTable(self.config.block_size, self.gpu_allocator)
            for cpu_block in seq.block_table.get_logical_blocks():
                gpu_phys = self.gpu_allocator.allocate()
                new_table._blocks.append(
                    type(cpu_block)(
                        logical_index=cpu_block.logical_index,
                        block_size=self.config.block_size,
                        physical_block=gpu_phys,
                        num_filled_tokens=cpu_block.num_filled_tokens,
                    )
                )
                output.blocks_to_swap_in[cpu_block.physical_block_id] = gpu_phys.block_id
                self._cpu_block_owner.pop(cpu_block.physical_block_id, None)
            seq.block_table.free_all()
            seq.block_table = new_table
            seq.status = SequenceStatus.RUNNING

    # ------------------------------------------------------------------
    # Termination / cleanup
    # ------------------------------------------------------------------
    def free_seq(self, seq: Sequence) -> None:
        seq.block_table.free_all()

    def _free_seq_group(self, seq_group: SequenceGroup) -> None:
        for seq in seq_group:
            self.free_seq(seq)

    def free_finished_seq_groups(self) -> None:
        new_running: Deque[SequenceGroup] = deque()
        for sg in self.running:
            if sg.is_finished():
                self._free_seq_group(sg)
            else:
                new_running.append(sg)
        self.running = new_running

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def _make_metadata(
        self, seq_group: SequenceGroup, is_prompt: bool
    ) -> SequenceGroupMetadata:
        seq_data = {seq.seq_id: seq.get_token_ids() for seq in seq_group
                    if not seq.is_finished}
        block_tables = {
            seq.seq_id: seq.block_table.get_physical_block_ids()
            for seq in seq_group
            if not seq.is_finished
        }
        return SequenceGroupMetadata(
            request_id=seq_group.request_id,
            is_prompt=is_prompt,
            seq_data=seq_data,
            sampling_params=seq_group.sampling_params,
            block_tables=block_tables,
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def get_num_unfinished_seq_groups(self) -> int:
        return len(self.waiting) + len(self.running) + len(self.swapped)

    def has_unfinished_seqs(self) -> bool:
        return self.get_num_unfinished_seq_groups() > 0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Scheduler(waiting={len(self.waiting)}, running={len(self.running)}, "
            f"swapped={len(self.swapped)}, gpu_free="
            f"{self._num_free_gpu_blocks()})"
        )
