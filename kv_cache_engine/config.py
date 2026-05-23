"""Configuration objects for the KV cache paging system.

The :class:`KVCacheConfig` is the single source of truth for shapes, dtypes
and sizing decisions used throughout the engine. All other modules are
intentionally written to take an instance of this config so that test
fixtures can swap in tiny configurations without touching production code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Block sizes that are known-good for paged attention.  These mirror what
# vLLM ships with and were chosen because they evenly divide common warp /
# tile sizes on NVIDIA GPUs.
_SUPPORTED_BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)

# Bytes per element for the dtypes we currently support.  Quantised types
# (INT8) carry an extra per-block scale that is accounted for separately
# in :func:`KVCacheConfig.bytes_per_element_with_scale`.
_DTYPE_BYTES = {
    torch.float32: 4,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int8: 1,
    torch.uint8: 1,
}


class KVCacheConfigError(ValueError):
    """Raised when a :class:`KVCacheConfig` instance fails validation."""


@dataclass
class KVCacheConfig:
    """Static configuration for the KV cache paging engine.

    The dataclass intentionally captures every shape-determining parameter
    that downstream modules need.  Any change to a field that affects
    tensor shapes (``num_layers``, ``num_heads``, ``head_dim``,
    ``block_size``, ``dtype``) is a breaking change for an in-flight
    :class:`~kv_cache_engine.cache_engine.CacheEngine`; rebuild the engine
    after mutating these values.

    Attributes:
        num_layers: Number of transformer layers (each layer owns its own
            K and V cache tensors).
        num_heads: Number of attention heads per layer.
        head_dim: Size of each attention head.
        block_size: Number of tokens stored per physical block.  A larger
            block reduces table-lookup overhead but wastes memory when
            sequences are short; 16 is the vLLM default.
        max_num_blocks: Maximum number of physical blocks on the GPU.
        num_cpu_blocks: Number of physical blocks reserved on the CPU for
            swap-out.  ``0`` disables CPU swapping entirely.
        dtype: Element dtype of the KV cache.  ``torch.float16`` or
            ``torch.bfloat16`` are the most common choices.
        max_seq_len: Hard cap on the length (prompt + output) of any
            sequence.  Used to size the per-sequence block table.
        gpu_memory_utilization: Fraction of total GPU memory the engine is
            allowed to use.  ``0.90`` leaves 10% for activations, weights
            and CUDA workspace.
        swap_space_gb: Total CPU swap space in GiB.  This is informational
            (used by :func:`derive_num_cpu_blocks`) but does not by itself
            allocate any memory.
        enable_prefix_caching: Whether to share KV blocks across sequences
            with identical prompt prefixes.
        enable_chunked_prefill: Whether the scheduler may split a long
            prefill across multiple steps.
        max_num_seqs: Maximum number of sequences scheduled concurrently.
        max_num_batched_tokens: Hard cap on the number of tokens processed
            in a single scheduler step (combined prefill + decode).
        watermark: Fraction of free blocks that must remain available
            after admitting a new sequence.  Prevents thrashing.
        device: torch device string ("cuda", "cuda:0", or "cpu").  CPU is
            supported for the reference implementation and for tests.
        kv_cache_scale_dtype: dtype for per-block quantisation scales when
            ``dtype`` is ``torch.int8``.  Ignored otherwise.
    """

    # --- shape parameters ------------------------------------------------
    num_layers: int
    num_heads: int
    head_dim: int
    block_size: int = 16

    # --- pool sizing -----------------------------------------------------
    max_num_blocks: int = 4096
    num_cpu_blocks: int = 2048

    # --- dtypes / device -------------------------------------------------
    dtype: torch.dtype = torch.float16
    device: str = "cpu"  # default to CPU; tests run without a GPU

    # --- runtime knobs ---------------------------------------------------
    max_seq_len: int = 8192
    gpu_memory_utilization: float = 0.90
    swap_space_gb: float = 4.0
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = False
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 2048
    watermark: float = 0.01
    kv_cache_scale_dtype: Optional[torch.dtype] = None

    # --- placeholders set by __post_init__ -------------------------------
    bytes_per_element: int = field(init=False, repr=False, default=0)

    def __post_init__(self) -> None:
        self._validate()
        self.bytes_per_element = _DTYPE_BYTES[self.dtype]
        logger.debug(
            "KVCacheConfig: layers=%d heads=%d head_dim=%d block_size=%d "
            "max_num_blocks=%d dtype=%s device=%s",
            self.num_layers,
            self.num_heads,
            self.head_dim,
            self.block_size,
            self.max_num_blocks,
            self.dtype,
            self.device,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def _validate(self) -> None:
        if self.num_layers <= 0:
            raise KVCacheConfigError(f"num_layers must be positive, got {self.num_layers}")
        if self.num_heads <= 0:
            raise KVCacheConfigError(f"num_heads must be positive, got {self.num_heads}")
        if self.head_dim <= 0:
            raise KVCacheConfigError(f"head_dim must be positive, got {self.head_dim}")
        if self.block_size not in _SUPPORTED_BLOCK_SIZES:
            raise KVCacheConfigError(
                f"block_size {self.block_size} is not in supported set "
                f"{_SUPPORTED_BLOCK_SIZES}"
            )
        if self.max_num_blocks <= 0:
            raise KVCacheConfigError(
                f"max_num_blocks must be positive, got {self.max_num_blocks}"
            )
        if self.num_cpu_blocks < 0:
            raise KVCacheConfigError(
                f"num_cpu_blocks must be non-negative, got {self.num_cpu_blocks}"
            )
        if self.dtype not in _DTYPE_BYTES:
            raise KVCacheConfigError(f"unsupported dtype: {self.dtype}")
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise KVCacheConfigError(
                f"gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization}"
            )
        if not (0.0 <= self.watermark < 1.0):
            raise KVCacheConfigError(
                f"watermark must be in [0, 1), got {self.watermark}"
            )
        if self.max_seq_len <= 0:
            raise KVCacheConfigError(
                f"max_seq_len must be positive, got {self.max_seq_len}"
            )
        if self.max_num_seqs <= 0:
            raise KVCacheConfigError(
                f"max_num_seqs must be positive, got {self.max_num_seqs}"
            )
        if self.max_num_batched_tokens <= 0:
            raise KVCacheConfigError(
                f"max_num_batched_tokens must be positive, "
                f"got {self.max_num_batched_tokens}"
            )

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------
    def bytes_per_element_with_scale(self) -> float:
        """Return the effective bytes per element including quantisation scales.

        For dense fp16/bf16/fp32 this is simply :attr:`bytes_per_element`.
        For int8 storage we amortise a single fp16 scale across each
        block, which adds ``2 / block_size`` bytes per element.
        """
        base = float(self.bytes_per_element)
        if self.dtype == torch.int8:
            scale_dtype = self.kv_cache_scale_dtype or torch.float16
            base += _DTYPE_BYTES[scale_dtype] / self.block_size
        return base

    def bytes_per_token(self) -> int:
        """Return the number of bytes consumed per token across all layers.

        ``mem_per_token = 2 * num_layers * num_heads * head_dim * bytes``
        The leading ``2`` accounts for both the K and V tensors.
        """
        per_element = self.bytes_per_element_with_scale()
        return int(2 * self.num_layers * self.num_heads * self.head_dim * per_element)

    def bytes_per_block(self) -> int:
        """Return the number of bytes consumed by a single physical block.

        ``bytes_per_block = block_size * bytes_per_token``
        """
        return self.block_size * self.bytes_per_token()

    def max_blocks_per_seq(self) -> int:
        """Maximum number of logical blocks any one sequence can occupy."""
        return (self.max_seq_len + self.block_size - 1) // self.block_size

    def derive_num_cpu_blocks(self) -> int:
        """Compute how many CPU blocks fit in :attr:`swap_space_gb`."""
        if self.swap_space_gb <= 0:
            return 0
        bytes_per_block = self.bytes_per_block()
        if bytes_per_block == 0:
            return 0
        # 1 GiB = 1024**3 bytes
        return int((self.swap_space_gb * (1024 ** 3)) // bytes_per_block)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"KVCacheConfig(num_layers={self.num_layers}, num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}, block_size={self.block_size}, "
            f"max_num_blocks={self.max_num_blocks}, dtype={self.dtype}, "
            f"device={self.device!r})"
        )
