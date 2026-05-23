"""Sequence and SequenceGroup abstractions.

A :class:`Sequence` is one decoding trajectory.  A :class:`SequenceGroup`
ties together sequences that share a prompt (e.g. ``n>1`` parallel
sampling or beam search) so that they can share KV blocks for the
prompt prefix via copy-on-write.
"""

from __future__ import annotations

import enum
import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from .block_table import BlockTable

logger = logging.getLogger(__name__)


class SequenceStatus(str, enum.Enum):
    """Lifecycle states for a :class:`Sequence`."""

    WAITING = "waiting"
    RUNNING = "running"
    SWAPPED = "swapped"
    FINISHED_STOPPED = "finished_stopped"
    FINISHED_LENGTH_CAPPED = "finished_length_capped"
    FINISHED_ABORTED = "finished_aborted"
    FINISHED_IGNORED = "finished_ignored"

    @staticmethod
    def is_finished(status: "SequenceStatus") -> bool:
        return status in _FINISHED_STATES


_FINISHED_STATES = frozenset(
    {
        SequenceStatus.FINISHED_STOPPED,
        SequenceStatus.FINISHED_LENGTH_CAPPED,
        SequenceStatus.FINISHED_ABORTED,
        SequenceStatus.FINISHED_IGNORED,
    }
)


class PreemptionMode(str, enum.Enum):
    """How a preempted sequence will be brought back later."""

    SWAP = "swap"
    RECOMPUTE = "recompute"


@dataclass
class SamplingParams:
    """Per-request sampling configuration.

    Only ``max_tokens`` and ``n`` actually influence scheduling; the
    other fields are recorded so a downstream sampler can honour them.
    """

    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop_sequences: List[str] = field(default_factory=list)
    stop_token_ids: List[int] = field(default_factory=list)
    n: int = 1
    best_of: Optional[int] = None
    use_beam_search: bool = False
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")
        if self.n <= 0:
            raise ValueError(f"n must be positive, got {self.n}")
        if self.best_of is None:
            self.best_of = self.n
        elif self.best_of < self.n:
            raise ValueError(
                f"best_of ({self.best_of}) must be >= n ({self.n})"
            )
        if not (0.0 <= self.temperature):
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")


# Counters are module level so seq_ids stay unique across all
# SequenceGroups within a single process.
_seq_id_counter = itertools.count()


def _next_seq_id() -> int:
    return next(_seq_id_counter)


class Sequence:
    """One decoding trajectory.

    Attributes:
        seq_id: Unique integer identifier (process-wide).
        prompt_token_ids: Frozen list of prompt token ids.
        output_token_ids: List of generated token ids; grows during decode.
        block_table: Page table tracking the KV-cache footprint.
        status: Current :class:`SequenceStatus`.
        sampling_params: The sampling configuration this sequence
            inherits from its :class:`SequenceGroup`.
    """

    def __init__(
        self,
        prompt_token_ids: List[int],
        sampling_params: SamplingParams,
        block_table: BlockTable,
        seq_id: Optional[int] = None,
    ) -> None:
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must contain at least one token")
        self.seq_id: int = seq_id if seq_id is not None else _next_seq_id()
        self.prompt_token_ids: List[int] = list(prompt_token_ids)
        self.output_token_ids: List[int] = []
        self.block_table: BlockTable = block_table
        self.status: SequenceStatus = SequenceStatus.WAITING
        self.sampling_params: SamplingParams = sampling_params
        self.cumulative_logprob: float = 0.0
        # Bookkeeping for chunked prefill.
        self.num_prompt_tokens_processed: int = 0
        self.finish_reason: Optional[str] = None

    # ------------------------------------------------------------------
    # Token bookkeeping
    # ------------------------------------------------------------------
    def append_token_id(self, token_id: int, logprob: float = 0.0) -> None:
        """Append one decoded token and grow the block table to fit."""
        if self.is_finished:
            raise RuntimeError(
                f"Cannot append to finished Sequence {self.seq_id}"
            )
        self.output_token_ids.append(token_id)
        self.cumulative_logprob += logprob
        self.block_table.append_token_slots(1)

    def get_token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids

    def get_last_token_id(self) -> int:
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]

    def get_len(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def get_prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    def get_output_len(self) -> int:
        return len(self.output_token_ids)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def is_finished(self) -> bool:
        return SequenceStatus.is_finished(self.status)

    def finish(self, reason: str, status: SequenceStatus) -> None:
        if not SequenceStatus.is_finished(status):
            raise ValueError(f"{status} is not a terminal state")
        self.status = status
        self.finish_reason = reason
        logger.debug("Sequence %d finished: %s", self.seq_id, reason)

    def check_stop(self) -> bool:
        """Update :attr:`status` to a finished state if a stop condition is met."""
        params = self.sampling_params
        if self.get_output_len() >= params.max_tokens:
            self.finish("max_tokens", SequenceStatus.FINISHED_LENGTH_CAPPED)
            return True
        if (
            not params.ignore_eos
            and self.output_token_ids
            and self.output_token_ids[-1] in params.stop_token_ids
        ):
            self.finish("eos", SequenceStatus.FINISHED_STOPPED)
            return True
        return False

    # ------------------------------------------------------------------
    # Forking (beam search / n>1)
    # ------------------------------------------------------------------
    def fork(self, new_seq_id: Optional[int] = None) -> "Sequence":
        """Clone the sequence sharing KV blocks via :meth:`BlockTable.fork`."""
        forked_table = self.block_table.fork()
        child = Sequence(
            prompt_token_ids=self.prompt_token_ids,
            sampling_params=self.sampling_params,
            block_table=forked_table,
            seq_id=new_seq_id,
        )
        child.output_token_ids = list(self.output_token_ids)
        child.status = self.status
        child.num_prompt_tokens_processed = self.num_prompt_tokens_processed
        child.cumulative_logprob = self.cumulative_logprob
        return child

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Sequence(id={self.seq_id}, status={self.status.value}, "
            f"prompt_len={self.get_prompt_len()}, "
            f"output_len={self.get_output_len()})"
        )


class SequenceGroup:
    """A collection of sequences that share an originating prompt.

    All sequences in the group share the same :class:`SamplingParams`
    and were spawned from a single user request.  The group is the unit
    of scheduling -- a :class:`Scheduler` step never splits sequences
    within a group across batches.
    """

    def __init__(
        self,
        request_id: str,
        seqs: List[Sequence],
        sampling_params: SamplingParams,
        arrival_time: Optional[float] = None,
    ) -> None:
        if not seqs:
            raise ValueError("SequenceGroup must contain at least one Sequence")
        self.request_id: str = request_id
        self.sampling_params: SamplingParams = sampling_params
        self.arrival_time: float = (
            arrival_time if arrival_time is not None else time.monotonic()
        )
        self._seqs_dict = {s.seq_id: s for s in seqs}

    # ------------------------------------------------------------------
    # Membership / lookup
    # ------------------------------------------------------------------
    def add(self, seq: Sequence) -> None:
        self._seqs_dict[seq.seq_id] = seq

    def remove(self, seq_id: int) -> None:
        self._seqs_dict.pop(seq_id, None)

    def get_seqs(
        self, status: Optional[SequenceStatus] = None
    ) -> List[Sequence]:
        if status is None:
            return list(self._seqs_dict.values())
        return [s for s in self._seqs_dict.values() if s.status == status]

    def get_num_seqs(self, status: Optional[SequenceStatus] = None) -> int:
        return len(self.get_seqs(status))

    def get_unfinished_seqs(self) -> List[Sequence]:
        return [s for s in self._seqs_dict.values() if not s.is_finished]

    def get_finished_seqs(self) -> List[Sequence]:
        return [s for s in self._seqs_dict.values() if s.is_finished]

    def is_finished(self) -> bool:
        return all(s.is_finished for s in self._seqs_dict.values())

    def is_prefill(self) -> bool:
        """True if any sequence is still in its prompt-processing phase."""
        return any(
            s.num_prompt_tokens_processed < s.get_prompt_len()
            for s in self._seqs_dict.values()
        )

    # ------------------------------------------------------------------
    # Iteration
    # ------------------------------------------------------------------
    def __iter__(self) -> Iterable[Sequence]:
        return iter(self._seqs_dict.values())

    def __len__(self) -> int:
        return len(self._seqs_dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SequenceGroup(request_id={self.request_id!r}, "
            f"n_seqs={len(self._seqs_dict)})"
        )


@dataclass
class SequenceGroupMetadata:
    """Metadata for a single sequence group in a scheduler step.

    This is the data shipped from the scheduler to the model worker --
    it carries enough information to build the model's attention masks
    and slot mappings without holding a Python reference back to the
    full :class:`SequenceGroup` object.
    """

    request_id: str
    is_prompt: bool
    seq_data: dict  # seq_id -> token ids
    sampling_params: SamplingParams
    block_tables: dict  # seq_id -> List[int] (physical block ids)
    do_sample: bool = True
    token_chunk_size: Optional[int] = None
