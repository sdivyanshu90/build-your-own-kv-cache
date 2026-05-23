"""Paged-attention kernel interface.

The :class:`PagedAttentionBackend` exposes two operations:

* :meth:`write_to_cache` -- scatter freshly computed (K, V) entries
  into the paged cache via per-token slot mappings.
* :meth:`forward` -- compute scaled dot-product attention where the
  keys and values are gathered from the paged cache.

A correct, pure-PyTorch CPU implementation is provided.  The hot
fused-CUDA path is sketched in :meth:`_paged_attention_cuda_stub` so it
is clear what would change in a production build (and so any caller
that mistakenly hits the GPU path receives a useful error rather than
silently falling back).
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch

from .config import KVCacheConfig

logger = logging.getLogger(__name__)


class AttentionBackendError(RuntimeError):
    """Raised on misuse of :class:`PagedAttentionBackend`."""


class PagedAttentionBackend:
    """Paged scaled-dot-product attention with a CPU reference path.

    Tensor shape conventions
    ------------------------
    All shapes use ``H`` for heads, ``D`` for head_dim, ``B`` for
    block_size.

    * ``query``: ``[num_tokens, H, D]`` (one row per query position)
    * ``key`` / ``value``: ``[num_tokens, H, D]`` (the new KV entries)
    * ``key_cache`` / ``value_cache``: ``[num_blocks, H, D, B]``
    * ``block_tables``: ``[batch, max_blocks_per_seq]`` (int32)
    * ``seq_lens``: ``[batch]`` (int32, *includes* the new token)
    * ``slot_mappings``: ``[num_tokens]`` (int64); the flat slot id for
      each new token (``block_id * block_size + offset``).
    """

    def __init__(self, config: KVCacheConfig) -> None:
        self.config = config
        self.block_size = config.block_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        # Standard 1/sqrt(d) attention scale.
        self.scale = 1.0 / math.sqrt(self.head_dim)

    # ==================================================================
    # Scatter: write new KV entries into the paged cache
    # ==================================================================
    def write_to_cache(
        self,
        key: torch.Tensor,         # [num_tokens, H, D]
        value: torch.Tensor,       # [num_tokens, H, D]
        key_cache: torch.Tensor,   # [num_blocks, H, D, B]
        value_cache: torch.Tensor, # [num_blocks, H, D, B]
        slot_mappings: torch.Tensor,  # [num_tokens]
    ) -> None:
        """Scatter ``(key, value)`` rows into the paged cache.

        The slot mapping at position ``i`` is

            slot = block_id * block_size + offset

        which we decompose with ``divmod`` to index into the
        four-dimensional cache tensors.
        """
        self._validate_write(key, value, key_cache, value_cache, slot_mappings)
        num_tokens = key.shape[0]
        if num_tokens == 0:
            return
        # Decompose once -- vectorised div / mod is cheap on CPU and
        # avoids a per-token Python loop on small inputs.
        slot_mappings = slot_mappings.to(torch.long)
        block_ids = slot_mappings // self.block_size      # [num_tokens]
        offsets = slot_mappings % self.block_size         # [num_tokens]
        # We use a Python loop here because a fancy-index assignment
        # would have to allocate an intermediate index tensor of shape
        # [num_tokens, H, D] which dominates runtime for the CPU
        # reference path on tiny inputs.  A real CUDA kernel fuses this.
        for i in range(num_tokens):
            b = int(block_ids[i].item())
            o = int(offsets[i].item())
            # key/value layouts are [H, D] per token, but the cache
            # stores [H, D, B] per block -- so the token slot is the
            # last axis.
            key_cache[b, :, :, o] = key[i]
            value_cache[b, :, :, o] = value[i]

    # ==================================================================
    # Forward
    # ==================================================================
    def forward(
        self,
        query: torch.Tensor,             # [batch, H, D]
        key: torch.Tensor,               # [batch, H, D]
        value: torch.Tensor,             # [batch, H, D]
        key_cache: torch.Tensor,         # [num_blocks, H, D, B]
        value_cache: torch.Tensor,       # [num_blocks, H, D, B]
        block_tables: torch.Tensor,      # [batch, max_blocks_per_seq]
        seq_lens: torch.Tensor,          # [batch]
        max_seq_len: int,
        slot_mappings: Optional[torch.Tensor] = None,  # [batch]
    ) -> torch.Tensor:
        """Run paged attention for a decode step.

        Returns a ``[batch, H, D]`` tensor of attention outputs.

        If ``slot_mappings`` is provided we first scatter the new
        ``(key, value)`` into the cache.  Most callers will want this
        behaviour because the new K/V belong to the cache.
        """
        if query.device.type != "cpu":
            return self._paged_attention_cuda_stub(
                query, key, value, key_cache, value_cache,
                block_tables, seq_lens, max_seq_len, slot_mappings,
            )
        if slot_mappings is not None:
            self.write_to_cache(key, value, key_cache, value_cache, slot_mappings)
        return self._paged_attention_cpu(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
        )

    # ==================================================================
    # CPU reference implementation
    # ==================================================================
    def _paged_attention_cpu(
        self,
        query: torch.Tensor,             # [batch, H, D]
        key_cache: torch.Tensor,         # [num_blocks, H, D, B]
        value_cache: torch.Tensor,       # [num_blocks, H, D, B]
        block_tables: torch.Tensor,      # [batch, max_blocks_per_seq]
        seq_lens: torch.Tensor,          # [batch]
        max_seq_len: int,
    ) -> torch.Tensor:
        """Mathematically-exact reference paged attention (one row per seq)."""
        batch_size, num_heads, head_dim = query.shape
        if num_heads != self.num_heads or head_dim != self.head_dim:
            raise AttentionBackendError(
                f"query shape {tuple(query.shape)} disagrees with config "
                f"(H={self.num_heads}, D={self.head_dim})"
            )
        if block_tables.shape[0] != batch_size:
            raise AttentionBackendError(
                f"block_tables.shape[0]={block_tables.shape[0]} but "
                f"batch_size={batch_size}"
            )
        if seq_lens.shape[0] != batch_size:
            raise AttentionBackendError(
                f"seq_lens.shape[0]={seq_lens.shape[0]} but "
                f"batch_size={batch_size}"
            )

        out = torch.zeros_like(query)
        for b in range(batch_size):
            seq_len = int(seq_lens[b].item())
            if seq_len == 0:
                continue
            keys = self._gather_seq(key_cache, block_tables[b], seq_len)
            vals = self._gather_seq(value_cache, block_tables[b], seq_len)
            # keys/vals: [seq_len, H, D]
            q = query[b]                                # [H, D]
            # scores: [H, seq_len]
            scores = torch.einsum("hd,thd->ht", q, keys) * self.scale
            probs = torch.softmax(scores, dim=-1).to(vals.dtype)
            # out: [H, D]
            out[b] = torch.einsum("ht,thd->hd", probs, vals)
        return out

    def _gather_seq(
        self,
        cache: torch.Tensor,         # [num_blocks, H, D, B]
        block_table: torch.Tensor,   # [max_blocks_per_seq]
        seq_len: int,
    ) -> torch.Tensor:
        """Materialise a [seq_len, H, D] dense view of one sequence's cache."""
        block_size = self.block_size
        num_blocks = (seq_len + block_size - 1) // block_size
        gathered = torch.empty(
            (seq_len, self.num_heads, self.head_dim),
            dtype=cache.dtype,
            device=cache.device,
        )
        for blk_idx in range(num_blocks):
            phys = int(block_table[blk_idx].item())
            start = blk_idx * block_size
            end = min(start + block_size, seq_len)
            tokens_here = end - start
            # cache[phys] is [H, D, B] -- permute to [B, H, D] and slice.
            block_data = cache[phys].permute(2, 0, 1)  # [B, H, D]
            gathered[start:end] = block_data[:tokens_here]
        return gathered

    # ==================================================================
    # CUDA stub
    # ==================================================================
    def _paged_attention_cuda_stub(self, *args, **kwargs) -> torch.Tensor:
        """Placeholder for the fused CUDA kernel.

        A production build wires this up to ``vllm._C.ops.paged_attention_v1``
        (or the equivalent FlashAttention / TensorRT-LLM kernel).  The
        kernel performs the following in shared memory:

        1.  Cooperatively load the per-token query into registers.
        2.  Iterate over the sequence's block table; for each block,
            stream its 16 (or 32) KV rows through shared memory.
        3.  Compute softmax online (Maeve / online-softmax algorithm)
            to keep numerical stability without storing the full
            ``[H, seq_len]`` scores tensor.
        4.  Reduce the per-block partials into the final output tensor.

        The host-side bookkeeping is identical to the CPU reference -- only
        the inner-loop math is fused.
        """
        raise NotImplementedError(
            "Paged-attention CUDA kernel is not bundled with this reference "
            "implementation. Move tensors to CPU or wire in a kernel."
        )

    # ==================================================================
    # Sanity / validation helpers
    # ==================================================================
    def _validate_write(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mappings: torch.Tensor,
    ) -> None:
        if key.shape != value.shape:
            raise AttentionBackendError(
                f"key shape {tuple(key.shape)} != value shape "
                f"{tuple(value.shape)}"
            )
        if key.ndim != 3 or key.shape[-1] != self.head_dim or key.shape[-2] != self.num_heads:
            raise AttentionBackendError(
                f"key expected shape [N, {self.num_heads}, {self.head_dim}], "
                f"got {tuple(key.shape)}"
            )
        if key_cache.shape != value_cache.shape:
            raise AttentionBackendError("key_cache / value_cache shapes differ")
        if key_cache.shape[-1] != self.block_size:
            raise AttentionBackendError(
                f"cache trailing dim should be block_size={self.block_size}, "
                f"got {key_cache.shape[-1]}"
            )
        if slot_mappings.shape[0] != key.shape[0]:
            raise AttentionBackendError(
                f"slot_mappings length ({slot_mappings.shape[0]}) != "
                f"num_tokens ({key.shape[0]})"
            )

    # ==================================================================
    # Reference: naive dense attention for the test oracle
    # ==================================================================
    @staticmethod
    def naive_dense_attention(
        query: torch.Tensor,    # [batch, H, D]
        keys: torch.Tensor,     # [batch, seq_len, H, D]
        values: torch.Tensor,   # [batch, seq_len, H, D]
        seq_lens: torch.Tensor, # [batch]
    ) -> torch.Tensor:
        """Compute attention against a fully-materialised dense KV tensor.

        Provided here so test files have a single source of truth for
        the expected outputs.  Causal masking is implicit -- the caller
        is responsible for only including ``seq_len`` positions.
        """
        batch, num_heads, head_dim = query.shape
        scale = 1.0 / math.sqrt(head_dim)
        out = torch.zeros_like(query)
        for b in range(batch):
            n = int(seq_lens[b].item())
            if n == 0:
                continue
            k = keys[b, :n]                         # [n, H, D]
            v = values[b, :n]                       # [n, H, D]
            q = query[b]                            # [H, D]
            scores = torch.einsum("hd,nhd->hn", q, k) * scale
            probs = torch.softmax(scores, dim=-1).to(v.dtype)
            out[b] = torch.einsum("hn,nhd->hd", probs, v)
        return out
