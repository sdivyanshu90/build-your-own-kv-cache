# KV Cache Paging System — Design Document

This document describes the architecture and trade-offs of a paged-KV-cache
engine for transformer inference, inspired by vLLM's PagedAttention
(Kwon et al., 2023). It is intended for engineers who need to understand
*why* the system is built this way before reading the code.

---

## 1.1  Problem Statement

### Naive contiguous KV cache wastes memory

A transformer decoder, on each forward step, must read every previously
computed *(key, value)* pair from the start of the sequence. The
straightforward implementation is a single per-sequence tensor of shape

```
[ max_seq_len, num_heads, head_dim ]
```

allocated up front to the *maximum* possible sequence length so that no
realloc is ever needed. With a 32-layer 32-head model serving a batch
of `B` sequences at fp16, the K cache alone consumes

```
B * 32 * max_seq_len * 32 * 128 * 2 bytes = 256 * B * max_seq_len KiB
```

Two observations doom this scheme:

* **Length-distribution skew.** Production traffic is dominated by short
  outputs (median ~50–200 tokens) with a long tail. Allocating every
  request `max_seq_len = 8192` slots wastes 90%+ of the buffer for the
  median case. Empirical measurements in the vLLM paper put practical
  utilisation at 20–40% — i.e. **60–80% waste**.
* **External fragmentation.** When a request finishes, its giant
  contiguous slab is freed, but the next request might need a *different*
  size. The allocator has to either reuse the slab wastefully or compact
  memory (which moves data — extremely costly on GPUs).

### Memory wastage scales with `B · L`

Let `B` be the batch size and `L` the max sequence length. With a per-
token KV footprint `t = 2 · L_layers · H · d`, naive allocation reserves

```
mem_naive(B, L) = B · L · t
```

If the average actually-used length is `L̄`, the *waste* is

```
waste(B, L) = B · (L - L̄) · t
            = (1 - L̄/L) · mem_naive(B, L)
```

Both terms grow linearly in `B` and `L`. Doubling either doubles the
wasted bytes — the *fraction* wasted is set entirely by the gap between
`L̄` and `L`. For `L̄ = L/4`, **3 of every 4 bytes are wasted**, and the
absolute number grows without bound.

### Dynamic shapes break static allocation

Sequence lengths are determined token-by-token by the sampler (EOS,
stop strings, length cap). The engine cannot know up front how long a
sequence will run — yet the static scheme demands a fixed shape at
allocation time. Any realloc or copy is fatal to throughput because the
GPU's bandwidth is finite (≈3 TB/s on H100) and a 16 GB cache copy
costs >5 ms.

### Paging is the analogous OS solution

Operating systems solved this in 1962 with **virtual memory**. The
process sees a contiguous virtual address space; the OS backs it with
fixed-size physical page frames mapped through a page table. Free
frames are kept in a free list; eviction (paging out) reclaims memory
under pressure.

Our engine applies exactly the same idea to the KV cache. The atomic
unit of allocation becomes a fixed-size **physical block**; each
sequence owns a **block table** mapping its logical positions to those
physical blocks. Allocation, freeing, and shared-prefix forking all
reduce to constant-time pointer bookkeeping.

---

## 1.2  Core Concepts

### KV cache

For each token, attention produces a *key* and *value* vector per head
per layer. To compute attention for token `t`, the model needs the K
and V of every token `0..t-1`. Caching these means each decode step
costs `O(t)` rather than `O(t^2)`.

```
mem_per_token = 2 · num_layers · num_heads · head_dim · sizeof(dtype)
```

Term by term:

| Symbol | Meaning | Llama-3-70B example |
|--------|---------|---------------------|
| `2` | one tensor each for K and V | 2 |
| `num_layers` | transformer blocks | 80 |
| `num_heads` | KV heads (after GQA) | 8 |
| `head_dim` | per-head dimension | 128 |
| `sizeof(dtype)` | bytes per element | 2 (fp16) |

For Llama-3-70B that's `2 · 80 · 8 · 128 · 2 = 327,680 bytes ≈ 320 KiB
per token`. A 4096-token sequence consumes 1.25 GiB of KV memory per
sequence.

### Physical Block

The atomic unit of memory we hand out. Each physical block stores
`block_size` tokens worth of KV across all layers:

```
bytes_per_block = block_size · mem_per_token
```

For the Llama-3-70B example with `block_size=16`: `5 MiB` per block. An
80 GB GPU therefore holds roughly `80 GB / 5 MiB ≈ 16k` blocks once
we leave headroom for weights and activations.

**Block size trade-off**:
* Smaller blocks (1, 2) waste less memory on tail-of-sequence padding
  but pay more per-step bookkeeping overhead.
* Larger blocks (32, 64) amortise table-lookup cost across more tokens
  but waste up to `block_size - 1` tokens in each sequence's last block.
* Empirically `16` hits the sweet spot for fp16 GPUs (one block ≈ one
  cache line × heads × layers).

In code: see `KVCacheConfig.block_size` and `KVCacheConfig.bytes_per_block()`.

### Logical Block

A per-sequence handle that names a physical block plus a fill-count.
`LogicalBlock` tracks `num_filled_tokens` so we can spot when a block
is "full enough to be cached as a prefix" or "still has slots, eligible
for CoW."

### Block Table

An ordered list of `LogicalBlock`s. It *is* the per-sequence page
table:

```
block_table[ logical_index ].physical_block_id
```

Token at sequence-position `p` lives at

```
phys = block_table[p // block_size].physical_block_id
off  = p %  block_size
slot = phys · block_size + off
```

This `slot` is the single integer the attention kernel needs to scatter
the freshly computed (K, V) into the global cache tensor.

### Free List

The pool of physical block IDs the allocator hasn't given out. We use
`collections.deque` so both `popleft` (allocate) and `append` (free)
are O(1). With a free list, `allocate` and `free` are both **strictly
constant-time** regardless of fragmentation.

### Copy-on-Write (CoW)

The trick that makes prefix sharing safe. When two sequences want to
write to a *shared* block — beam search siblings, parallel sampling,
prefix-cache hits — we must not let one overwrite data the other still
depends on.

Mechanism:
1. Every physical block carries a `ref_count`.
2. `fork` increments `ref_count`; both holders now see the same block.
3. When a writer detects `ref_count > 1` *and* the block still has
   room (a full shared block needs no CoW — the writer will just
   allocate a new block for its overflow), the writer:
   * allocates a fresh physical block,
   * triggers a GPU-side byte-copy of the original block's contents,
   * decrements the original's ref_count (now back to 1 in the other
     holder),
   * replaces its `LogicalBlock` to point at the fresh block.

The byte-copy is dispatched to `CacheEngine.copy()` and queued on a
CUDA stream so it overlaps with the next attention kernel.

### Prefix Caching

If two requests start with the same prompt, they should share the K/V
blocks for that prefix. We hash prefixes via a **radix tree**: the
root is empty, each edge is one or more `block_size`-aligned chunks of
tokens, and each node stores the physical block IDs for those chunks.

A lookup walks the tree as far as the query matches and returns the
longest *whole-block* prefix. Two prompts that diverge mid-block don't
share that block — the radix tree's children are keyed by the full
first block, so divergence inside a block becomes two separate sibling
edges and no edge split is required.

### Eviction and Swapping

GPU memory is finite. When the free list runs out:

1. **Prefix-cache eviction (LRU).** Cached prefix blocks not currently
   referenced by any running sequence are reaped first. The radix tree
   walks its leaves in LRU order and frees blocks until the request
   fits.
2. **CPU offload (swap-out).** A running sequence's blocks are copied
   to pinned CPU memory and its `LogicalBlock`s rewritten to point at
   the new CPU block IDs. The sequence transitions to `SWAPPED`. When
   GPU memory frees up the sequence is **swapped in**: blocks are
   copied back to fresh GPU blocks and the sequence transitions back
   to `RUNNING`.
3. **Recompute fallback.** Tiny sequences (≤ 1 block) are cheaper to
   recompute from the prompt than to swap. They go back to `WAITING`
   with their block table freed; prefill will re-run from scratch.

Eviction priority: LRU within prefix cache, then youngest running
sequence (FCFS preserved among the older ones).

---

## 1.3  Architecture Overview

```
              ┌─────────────────┐
   request ─► │   API gateway   │
              └────────┬────────┘
                       │ add_seq_group()
                       ▼
              ┌─────────────────┐    schedule()
              │    Scheduler    │ ──────────────► SchedulerOutput
              │  WAITING /      │   (metadata,
              │  RUNNING /      │    swap_in,
              │  SWAPPED queues │    swap_out,
              └────────┬────────┘    blocks_to_copy)
                       │ holds
                       │
        ┌──────────────┴──────────────┐
        ▼              ▼              ▼
  ┌──────────┐  ┌──────────────┐  ┌────────────┐
  │BlockAlloc│  │  BlockTable  │  │ PrefixCache│
  │ (Gpu/Cpu)│  │   (per seq)  │  │(RadixTree) │
  └────┬─────┘  └──────────────┘  └────────────┘
       │ allocates
       │ block ids
       ▼
  ┌─────────────────┐         ┌─────────────────┐
  │  CacheEngine    │ ──────► │   PagedAttn     │
  │ (KV tensors,    │         │    Backend      │
  │  swap, copy)    │         │ (kernel iface)  │
  └─────────────────┘         └─────────────────┘
```

### Data flow per request

1. **Admit.** The driver wraps the prompt in a `SequenceGroup` (one
   `Sequence` per beam / parallel sample) and calls
   `scheduler.add_seq_group(sg)`. The group lands in `waiting`.
2. **Schedule (prefill).** Next `scheduler.schedule()`:
   * looks the prompt up in the prefix cache;
   * for the cached prefix, forks the matched physical blocks into the
     sequence's new `BlockTable` (no copy);
   * for the uncached suffix, allocates fresh blocks;
   * marks the sequence `RUNNING` and inserts the newly populated
     prompt blocks into the prefix cache for the next request.
3. **Worker executes prefill.** The model runs once over the full
   prompt; `PagedAttentionBackend.write_to_cache` scatters every
   token's (K, V) into the global cache tensors at the slots the
   block table chose.
4. **Decode loop.** Each subsequent `scheduler.schedule()`:
   * reserves one slot per running sequence by appending to its block
     table (allocates one new block if the tail block fills up);
   * emits CoW copies if the tail was shared and still had free slots.
5. **Worker executes one decode step.** Model produces one token per
   running sequence, writes K/V to the reserved slots, then the driver
   calls `sequence.append_token_id(tok)` to fill the slot.
6. **Finish.** When a sequence hits its max-tokens cap, an EOS token,
   or a user-specified stop string, the driver calls `check_stop()`.
   On the next `schedule()` the scheduler runs
   `free_finished_seq_groups()` to return all the sequence's blocks to
   the allocator.

### Threading

* **Scheduler thread** runs all of the bookkeeping above. Single-threaded
  by design — the allocator's lock is fine-grained but the queues are
  not, so concurrent `schedule()` calls would race.
* **Worker thread** holds the GPU. It executes the model and the
  swap/copy operations dispatched by the scheduler. The driver issues
  swap/copy on dedicated CUDA streams so they overlap with the model's
  forward pass.
* **Async prefetch.** A future optimisation: hand the next batch's
  block tables to the worker before the current step finishes, so the
  worker can pre-touch the relevant cache regions.

---

## 1.4  Memory Layout

### Cache tensor shape

Per layer:

```python
key_cache:   torch.Tensor   # [num_blocks, num_heads, head_dim, block_size]
value_cache: torch.Tensor   # [num_blocks, num_heads, head_dim, block_size]
```

The innermost axis is the token slot. This is the layout vLLM ships
with, chosen because:

* the attention kernel streams contiguous `block_size`-wide tiles
  through shared memory;
* a single block read brings in `block_size · head_dim` contiguous
  fp16s — i.e. one full cache line per head;
* writing a new (K, V) entry is a strided write whose stride is the
  trailing `block_size` axis.

### Indexing arithmetic

Token at sequence position `p`, layer `ℓ`, head `h`, dim `d`:

```
block_idx_in_seq = p // block_size                # 0, 1, 2, …
phys_block       = block_table[block_idx_in_seq]
offset_in_block  = p %  block_size

addr_K = &key_cache[ℓ][ phys_block, h, d, offset_in_block ]
addr_V = &value_cache[ℓ][ phys_block, h, d, offset_in_block ]
```

The *slot mapping* shipped to the kernel is just

```
slot[p] = phys_block · block_size + offset_in_block
```

which collapses the two-step lookup into a single integer that the CUDA
kernel can divmod in registers.

### Alignment

`bytes_per_block = block_size · 2 · L · H · D · sizeof(dtype)` is
always a multiple of 128 in practice because `block_size`, `head_dim`,
and `sizeof(dtype)` are all powers of two. CUDA's `cudaMallocAsync` and
PyTorch's caching allocator align to 256 bytes, so each block sits on a
sector boundary — important for coalesced reads from the L2 cache.

### Mixed precision

* **fp16 / bf16** — direct storage, 2 bytes/element.
* **fp32** — 4 bytes/element, used in the test reference for stable
  comparisons against `torch.softmax`.
* **int8** — 1 byte/element plus a per-block fp16 scale. The amortised
  cost is `1 + 2/block_size` bytes/element, captured in
  `KVCacheConfig.bytes_per_element_with_scale()`. The scale is stored
  in a sidecar tensor of shape `[num_blocks, num_heads]` (omitted from
  the reference build but the config arithmetic accounts for it).

---

## 1.5  Scheduler Design

### Sequence states

```
                  add_seq_group()
                       │
                       ▼
                  ┌─────────┐  schedule() admits
                  │ WAITING │ ───────────────────► RUNNING
                  └─────────┘                       │
                       ▲                            │
        recompute      │  preempt under pressure    │
        preempt        │                            ▼
                       │                       ┌─────────┐
                       │      swap_in          │ SWAPPED │
                       └───────────────────────┴────┬────┘
                                                    │
                              check_stop()          ▼
                                              ┌──────────┐
                                              │ FINISHED │
                                              └──────────┘
```

### Scheduling policy

* **FCFS** by default. Each queue (`waiting`, `running`, `swapped`) is
  a `deque`. Older sequences are at the head.
* **Continuous batching**: every step we admit as many new sequences
  as fit, alongside the existing running ones. There's no notion of a
  fixed batch — the batch is whatever fits.
* **Priorities** are intentionally absent in this reference build.
  Adding them is a one-line change: replace `deque` with `heapq` and
  use `(priority, arrival_time)` as the key.

### Preemption

When a running sequence can't grow its block table:

| Condition                          | Mode       |
|------------------------------------|------------|
| CPU swap configured AND seq > 1 block | **SWAP**   |
| Otherwise                          | **RECOMPUTE** |

The victim is the *newest* running sequence (the tail of `running`),
which preserves FCFS among the older ones.

### Chunked prefill

For prompts longer than the available `max_num_batched_tokens` (a
single-step budget), `enable_chunked_prefill=True` lets the scheduler
prefill the prompt in slices over multiple steps, interleaved with
decode batches. This trades latency for throughput: decode steps stay
fast while a long prompt warms up. The reference build flips the flag
but always slices the whole prompt at once; production code would
split the prompt across steps.

### Continuous batching mid-flight

Because admission, decode, and termination are all just queue
operations during a single `schedule()` call, new requests join the
batch on the very next step — no draining or barrier required. The
worker doesn't even notice that the batch composition changed; it just
reads the new metadata.

---

## 1.6  Performance Analysis

### Throughput model

Tokens/sec on a single GPU:

```
T = (batch_size_effective · clock_per_step) ⁻¹
```

where `batch_size_effective` is the number of sequences that fit in
GPU memory and `clock_per_step` is the model's compute time for one
decode step at that batch size.

Paging lets `batch_size_effective` rise from `mem_total / (max_seq_len · t)`
(naive) to `mem_total / (avg_seq_len · t · 1.05)` (paged, with ≤5%
fragmentation in the tail block). For `avg_seq_len = max_seq_len / 4`,
this is a **~4× increase** in effective batch size, which translates
directly to throughput because attention is bandwidth-bound and
linearly scales with batch.

### Memory efficiency

| Scheme                  | Useful / allocated       |
|-------------------------|---------------------------|
| Naive contiguous        | `L̄ / L_max`              |
| Paged (no prefix cache) | `L̄ / (L̄ + block_size/2)` |
| Paged + prefix sharing  | `L̄ / (L̄ + block_size/2)` minus shared prefix tokens |

With `block_size = 16` and `L̄ = 256`, paged utilisation is
`256 / 264 ≈ 97%` vs. ~12% naive (assuming `L_max = 2048`).

### Overhead analysis

| Operation          | Big-O                | Wall-clock (typical)       |
|--------------------|----------------------|----------------------------|
| `allocate()`       | O(1)                 | 50 ns (Python deque pop)   |
| `free()`           | O(1)                 | 50 ns                      |
| Block-table lookup | O(blocks_per_seq) ≈ O(L / block_size) | 1 µs for L=2k, B=16 |
| Prefix-cache match | O(L)                 | 5 µs for L=2k              |
| CoW copy           | O(block_size · H · D · L_layers) per layer | 10 µs on H100 |
| Swap (1 block)     | O(block_size · H · D · L_layers) per layer | 50 µs (PCIe Gen5) |

The scheduler itself contributes <100 µs/step at B=64. The model's
forward pass takes ~10 ms — the scheduling overhead is <1%.

---

## 1.7  Limitations & Future Work

* **Tensor-parallel KV.** With TP, K and V are split across GPUs. The
  block ID must be replicated across all TP ranks because every rank
  needs the same blocks for the same sequences. The reference build is
  single-GPU; extending it requires (a) broadcasting `SchedulerOutput`
  to all ranks and (b) one `CacheEngine` per rank.
* **KV cache quantisation.** Storing K/V at int8 (or even 4-bit) more
  than doubles the effective cache capacity. The config plumbs through
  a scale dtype but the actual quantise/dequantise are stubs.
* **Disaggregated prefill/decode.** Production deployments are
  beginning to split prefill (compute-bound) and decode (memory-bound)
  onto separate GPU pools. The KV cache for a prefilled prompt is then
  *migrated* over RDMA to a decode worker. The block-table representation
  makes this straightforward: serialise the block table and ship the
  blocks; the recipient creates its own block IDs and updates its
  table.
* **Speculative decoding integration.** Spec decoding writes K/V for
  draft tokens and then has to roll them back when the verifier
  rejects them. The block table already supports this — just call
  `append_token_slots(n)` for the drafts and roll back
  `num_filled_tokens` by `n` on rejection — but the reference build
  doesn't expose a high-level API for it.
* **Multi-modal KV** (vision encoders that produce additional KV per
  image patch) needs an extra "owner" axis on the block to distinguish
  text vs. image KV when computing attention masks.

---
