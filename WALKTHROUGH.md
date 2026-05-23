# Walkthrough: One Request, End to End

This document traces a single request through the engine, then a second
request that shares a prompt prefix with the first, to make every
scheduling and bookkeeping step concrete.

We pick configuration values small enough to draw on paper:

```python
KVCacheConfig(
    num_layers=2,
    num_heads=2,
    head_dim=4,
    block_size=4,         # 4 tokens per physical block
    max_num_blocks=8,
    enable_prefix_caching=True,
)
```

`block_size=4` makes every diagram fit; in production `16` is more
typical.

---

## Part 1 — A single request, prefill through finish

### Step 0: request arrives

```
prompt = "The capital of France is"
max_tokens = 10
```

Tokenise (using a dummy tokenizer so the IDs are readable):

```
"The"      -> 101
"capital"  -> 102
"of"       -> 103
"France"   -> 104
"is"       -> 105
```

So `prompt_token_ids = [101, 102, 103, 104, 105]`, length **5**.

The driver wraps it:

```python
sg = SequenceGroup(
    request_id="r1",
    seqs=[Sequence(prompt_token_ids, sampling, BlockTable(...))],
    sampling_params=SamplingParams(max_tokens=10),
)
scheduler.add_seq_group(sg)
```

State after admission:

```
waiting:  [ r1 ]
running:  []
swapped:  []

allocator: free=8  blocks=[0,1,2,3,4,5,6,7]
```

### Step 1: prefill

`scheduler.schedule()` runs. Prompt is 5 tokens, requires
`ceil(5 / 4) = 2` blocks.

Allocator pops 2 blocks (IDs 0 and 1). Block table for seq r1.0:

```
         logical 0          logical 1
       ┌──────────┐       ┌──────────┐
seq r1 │ phys=0   │       │ phys=1   │
       │ filled=4 │       │ filled=1 │
       └──────────┘       └──────────┘
       slots:               slots:
       [101,102,103,104]   [105, _ , _ , _ ]
       (offset 0..3)       (offset 0)
```

Worker runs the model in prompt mode, producing K/V for each of the
5 tokens. Slot mappings:

```
token "The"     pos 0 -> slot = 0*4 + 0 = 0
token "capital" pos 1 -> slot = 0*4 + 1 = 1
token "of"      pos 2 -> slot = 0*4 + 2 = 2
token "France"  pos 3 -> slot = 0*4 + 3 = 3
token "is"      pos 4 -> slot = 1*4 + 0 = 4
```

`PagedAttentionBackend.write_to_cache` scatters those 5 (K, V) pairs
into `key_cache[0, :, :, 0..3]`, `key_cache[1, :, :, 0]`, and the
matching `value_cache` slots, for **every layer**.

State after prefill:

```
waiting:  []
running:  [ r1 ]
swapped:  []

allocator: free=6  blocks=[2,3,4,5,6,7]
prefix_cache: insert [101..104] → block 0  (only full blocks are cached)
```

### Step 2: decode token 1

`scheduler.schedule()` again. r1 is RUNNING. `_append_slot_for_decode`:

* Tail block is `phys=1`, `filled=1`. Not shared, so no CoW.
* `append_token_slots(1)` → reserve `(phys=1, offset=1)`. Roll the fill
  count back from 2 to 1 so the worker can refill it.

Worker decodes one token, say `106 ("Paris")`. Driver calls
`seq.append_token_id(106)`. That writes (K, V) at slot `1*4+1 = 5` and
bumps `num_filled_tokens` back to 2.

```
seq r1 block table:  phys=0 (filled 4/4)  →  phys=1 (filled 2/4)
output_token_ids: [106]
```

### Step 3: decode token 2

* Tail still has 2 free slots. Reserve slot `(1, 2)`. Worker decodes
  `107`. `append_token_id(107)`.

```
phys=1 filled 3/4
```

### Step 4: decode token 3

* Tail has 1 free slot. Reserve slot `(1, 3)`. Worker decodes `108`.

```
phys=1 filled 4/4  ← block is now full
```

The block table is still `[phys=0, phys=1]`.

### Step 5: decode token 4 — **new block allocated**

* `_append_slot_for_decode` calls `ensure_last_block_not_shared` (no-op
  since not shared) and then `append_token_slots(1)`. Tail is full →
  allocator pops block 2.

```
seq r1 block table:  phys=0 (4/4)  →  phys=1 (4/4)  →  phys=2 (0/4)
```

Slot reserved at `(2, 0)`. Worker decodes `109`. Block 2 fills to 1.

```
allocator: free=5  blocks=[3,4,5,6,7]
```

### Steps 6 — 10: continued decode

Tokens 110..114 fill block 2 up to offset 3 (slots `(2,1)..(2,4)` —
the fifth one spills, allocating block 3 if we needed it). With
`max_tokens=10`, the sequence stops after 10 generated tokens:

```
output_token_ids = [106, 107, 108, 109, 110, 111, 112, 113, 114, 115]
```

After the 10th token, `check_stop()` sets `status = FINISHED_LENGTH_CAPPED`.

Block table at the end:

```
phys=0 (4/4)  →  phys=1 (4/4)  →  phys=2 (4/4)  →  phys=3 (3/4)
```

### Step 11: cleanup

Next `scheduler.schedule()` starts by calling
`free_finished_seq_groups()`, which:

* Calls `block_table.free_all()` → blocks 0, 1, 2, 3 are returned to
  the free list. (Block 0 is still referenced by the prefix cache, so
  its ref_count goes from 2 down to 1 — it stays alive.)

```
allocator: free=7  blocks=[3,4,5,6,7,1,2]   # 0 still pinned by prefix cache
```

The prefix cache still references block 0 with the prompt prefix
[101, 102, 103, 104] → ready to share with future requests.

---

## Part 2 — Prefix sharing across two requests

### Request A

```
prompt = "Paris is the capital of France. The Eiffel Tower is"
```

After prefill (assume 12 tokens, `block_size=4` → 3 blocks),
block table is `[A0, A1, A2]`. Prompts beyond the 12 tokens are
written into `A2`'s remaining slots; suppose 11 of the 12 prompt
tokens populate A2's first 3 slots.

Prefix cache insertion:

```
radix tree:
  root
    └─ ("Paris is the capital") → [A0]
                                 token_ids=[P,i,t,c]
                                 phys=[A0]
                                 ref_count=1 (held by seq A)
```

(Only blocks fully populated by the prompt — the first 2 here — are
indexed. Actually with 12 prompt tokens and 3 blocks, all 3 are full
during prompt processing, so `[A0, A1, A2]` go in.)

### Request B arrives

```
prompt = "Paris is the capital of France. The Louvre is"
```

The two prompts share the first ~9 tokens, which round down to 8 (two
full blocks of size 4). Lookup:

```
PrefixCache.match_prefix(prompt_B)
  → matched_tokens = 8
  → matched_block_ids = [A0, A1]
```

Scheduler allocates B's block table:

```python
bt = BlockTable(block_size=4, allocator)
bt.allocate_with_prefix([A0, A1], num_tokens=11)
# - forks A0 and A1 (ref_counts go to 2)
# - allocates 1 fresh block (B2) for the remaining 3 tokens
```

Final state:

```
Request A block table:  [A0]→[A1]→[A2]
Request B block table:  [A0]→[A1]→[B2]
                          ^   ^
                          shared (ref_count=2)
```

### Decode step on Request B

When B produces its first decoded token, `_append_slot_for_decode`
inspects B's tail block `B2`. **`B2` is private** (only B holds it), so
no CoW. New token writes into `B2` at the next free offset.

**Subtle case**: what if B's tail were `A1` (i.e. B's prompt was
exactly 8 tokens, ending on a block boundary, and our prefix match
returned just `A0`)? Then B's tail `A1` would be shared with A. The
scheduler:

1. Calls `ensure_last_block_not_shared()` → finds `A1` shared and
   partial (filled by the prompt only) → allocates `B1'`, emits
   `blocks_to_copy = {A1: [B1']}`.
2. `CacheEngine.copy({A1: [B1']})` runs the actual byte-copy on a CUDA
   stream while the model executes.
3. B's table becomes `[A0]→[B1']`. A is unaffected.

That's the **CoW trigger point**.

### Cleanup ordering

When request A finishes:

* A's `free_all()` decrements A0 → 1, A1 → 1, A2 → 0.
* A2 returns to the free list.
* A0 and A1 stay alive because B (and the prefix cache) still hold
  references.

When request B finishes:

* B's `free_all()` decrements A0 → 0 (held only by prefix cache), A1 →
  0 (same), B2 → 0.
* A0, A1, B2 all return to the free list — **except** A0 and A1 are
  still pinned by the prefix cache for future hits.

Eviction reclaims them only when LRU eviction is triggered and they
remain unreferenced.

---

## Why this matters

A single shared prefix between two requests, for an 80-layer model with
fp16 KV, saves ~10 MiB per cached block. For a multi-tenant API serving
similar system prompts to thousands of users, prefix sharing alone can
double effective throughput. The walkthrough above is the exact
mechanism that makes it work.
