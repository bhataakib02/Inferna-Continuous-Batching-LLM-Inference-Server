# Phase 4 — KV-Cache Advanced Capabilities: Step 0 Architecture Audit

**Status:** AUDIT ONLY. No production code changed. No implementation performed.
This document traces the *actual* current code and proposes a design for
approval. Nothing here is implemented until explicitly approved.

**Scope reminder (Phase 4):** prefix reuse, refcounted/shared physical blocks,
copy-on-write, eviction under pressure, correct Scheduler/WorkerLoop
interaction, strong correctness guarantees. **NOT** in scope: GPU benchmarking,
in-kernel PagedAttention, vLLM, benchmark result changes, README/RESUME/ROADMAP
changes, Phase 5.

Files traced:
- `src/kv_cache/paged_cache.py` (PagedKVCache — physical source of truth)
- `src/kv_cache/manager.py` (KVCacheManager — admission accounting only)
- `src/scheduler/scheduler.py`, `src/scheduler/request.py` (Scheduler, Sequence)
- `src/engine/worker.py` (WorkerLoop), `src/engine/engine.py` (InferenceEngine)
- `src/engine/runtime_contract.py`, `src/engine/runtime.py` (typed views/protocols)
- `src/metrics/exporter.py` (metrics registry)
- Tests: `tests/unit/test_paged_kv_physical_phase2.py`,
  `tests/unit/test_paged_kv_cache.py`, `tests/unit/test_kv_cache_manager.py`,
  `tests/integration/test_live_continuous_batching_phase3.py`,
  `tests/integration/test_lifecycle_hardening_phase4.py`,
  `tests/unit/test_lifecycle_cancellation_phase4.py`.

---

## A. Current KV Ownership Model

There are **two independent allocators**, and this is the single most important
fact for Phase 4:

1. **`PagedKVCache`** (`src/kv_cache/paged_cache.py`) — the **physical source of
   truth**. Owns the real K/V tensors and per-sequence block tables. Used by
   `InferenceEngine` during prefill/decode/evict.
2. **`KVCacheManager`** (`src/kv_cache/manager.py`) — an **accounting-only**
   page pool (integer page IDs, no tensors). Used *only* by the `Scheduler` for
   admission capacity checks. Its page IDs are a completely separate namespace
   from `PagedKVCache`'s physical block ids; they are never reconciled.

### Who owns a physical block?

Exactly one sequence, tracked in `PagedKVCache`:

- `self._block_tables: dict[str, list[int]]` — `sequence_id -> ordered physical
  block ids` (the block table; logical index = position in the list).
- `self._block_owner: dict[int, tuple[str, int]]` — reverse map
  `physical_block_id -> (sequence_id, logical_index)`, kept in lockstep with
  `_block_tables`.
- `self._free_blocks: list[int]` — the free list (LIFO; `pop()` from the end).

### How is ownership represented?

An integer physical block id is an index into the first dim of the dense
per-layer tensors `_k_blocks[layer]` / `_v_blocks[layer]` of shape
`(num_blocks, block_size, num_heads, head_dim)`. Ownership = presence of that id
in a sequence's `_block_tables` entry, mirrored in `_block_owner`. There is
deliberately **no per-block `Page` object** (documented decision in the module
docstring).

### Can exactly one sequence currently own a block?

**Yes — strictly one.** `allocate()` writes `self._block_owner[block_id] =
(sequence_id, base_logical + offset)`, a single-valued map. There is no concept
of shared ownership or reference counting anywhere. The Phase 2 test
`test_12_sequence_ownership_is_inspectable` asserts blocks of two sequences are
disjoint. **This is the exclusive-ownership assumption Phase 4 must relax.**

### How is release performed?

`PagedKVCache.free(sequence_id)`:
- pops the sequence's block table (idempotent no-op if absent),
- pops each block from `_block_owner`,
- `self._free_blocks.extend(table)` returns blocks to the pool.
- Free is **idempotent** (double-free safe) and **unconditional**: it assumes
  the sequence solely owns every block in its table. **Under sharing this is
  unsafe** — it would free a block still referenced by another sequence.

`KVCacheManager.free(sequence_id)` independently returns accounting page IDs.

### How is reuse performed?

Purely via the LIFO free list: `free()` returns ids, the next `allocate()`
`pop()`s them back out. Physical storage is pre-allocated once, so reusing a
block id reuses the same tensor memory (`test_9_reuse_hits_same_physical_storage`
proves `storage_data_ptr` is stable across free/realloc). **There is currently
no *content* reuse** — a reused block is overwritten; its prior KV is discarded.
Prefix caching (Phase 4) is exactly the missing capability to reuse *contents*.

### How does the reverse ownership map work?

`_block_owner: dict[int, (sequence_id, logical_index)]` is maintained in lockstep
with `_block_tables` on every `allocate`/`free`/`reset`. It gives O(1)
`owner_of`, `logical_index_of`, and corruption detection (a block owned by two
sequences would be visible). `ownership_map()` returns a copy for tests.

### Where is the free list?

`PagedKVCache._free_blocks` (physical). `KVCacheManager.free_pages`
(accounting). Two separate lists.

### What invariant guarantees no duplicate ownership?

The conservation invariant, enforced by tests
(`test_conservation_invariant_holds_through_lifecycle`,
`assert_kv_invariant`):
```
len(free_blocks) + sum(len(table) for table in block_tables) == num_blocks
len(ownership_map) == num_blocks - len(free_blocks)
free set is disjoint from owned set; owned ids are unique
```
This invariant **assumes each owned block is counted once** — i.e. it *encodes*
exclusive ownership. Phase 4 sharing will require reformulating it (see §K).

### What happens when a sequence is cancelled?

`Scheduler.cancel(id)` (`src/scheduler/scheduler.py`):
- PENDING: removed from queue, `mark_cancelled()` (→ terminal FINISHED,
  `cancelled=True`), defensive `kv_manager.free(id)` + `on_evict(id)` (both
  idempotent). It never allocated physical KV.
- ACTIVE: `mark_cancelled()` only. The next `Scheduler.step()` eviction pass
  frees it (accounting) and calls `on_evict` → `engine.evict_kv_cache` →
  `PagedKVCache.free`. Verified live by `test_cancel_while_decoding`.
- Unknown: no-op, returns False.

### What happens when a sequence fails?

In `WorkerLoop._step`, a prefill/decode exception marks **every sequence in that
batched forward** `mark_failed()` and immediately calls
`engine.evict_kv_cache(seq.id)` (= `PagedKVCache.free`) per sequence, then emits
an error event. A failed sequence is terminal and never decoded again. Because a
decode step is ONE batched forward, an exception fails the *whole* batch that
step (documented in `test_stress_lifecycle_mixed_outcomes`). Verified by
`test_prefill_failure_...`, `test_decode_failure_releases_kv`,
`test_allocation_failure_is_explicit_and_no_leak`.

### What happens when the scheduler evicts a sequence?

`Scheduler.step()` step 1: sequences where `is_finished()` (FINISHED or FAILED)
are removed from the active batch; for each, `kv_manager.free(seq.id)` (accounting)
and `on_evict(seq.id)` (→ physical free). Frees happen *before* new admissions so
capacity is available. Note: current "eviction" means **removing a terminal
sequence**, not evicting a *live* sequence under memory pressure. Phase 4 adds
the latter concept for *cache* blocks (not active blocks).

---

## B. Current Physical Storage Model

**Where the actual K/V values are stored:** `PagedKVCache._k_blocks` and
`_v_blocks`, each a `list[torch.Tensor]` of length `num_layers`; each tensor has
shape `(num_blocks, block_size, num_heads, head_dim)`, pre-allocated once with
`torch.zeros` at construction.

| Property | Value / source |
|---|---|
| Layout (per layer, K and V separately) | `(num_blocks, block_size, num_heads, head_dim)` |
| Block size | `block_size` (env `BLOCK_SIZE`, default 16; tests use 4/16) |
| Number of blocks | `num_blocks` (env `TOTAL_KV_PAGES`, default 1024; tests 8/64) |
| Layers | `num_layers` = model `num_hidden_layers` |
| KV heads | `num_heads` = model `num_key_value_heads` (GQA-aware; falls back to attention heads) |
| Head dimension | `head_dim` = `config.head_dim` or `hidden/num_attention_heads` |
| dtype | `next(model.parameters()).dtype` (fp16 on CUDA, else fp32) |
| device | engine device (CPU in this environment) |

- **Allocation behavior:** `allocate` pops from `_free_blocks` (LIFO), appends to
  the block table, updates `_block_owner`. `ensure_capacity(n_tokens)` allocates
  `ceil(n_tokens/block_size) - have` blocks. Raises `PagedKVCacheError` on
  exhaustion.
- **Write behavior:** `append(seq_id, layer_kv)` takes per-layer `(k,v)` for the
  NEW tokens `(num_new, heads, dim)`, grows capacity, writes each token into
  `_k_blocks[layer][block_id, slot]` / `_v_blocks[layer][block_id, slot]`,
  advances `_seq_lengths[seq_id]`. Slot = `token_pos % block_size`,
  block = `table[token_pos // block_size]`.
- **Read/gather behavior:** `gather(seq_id)` returns per-layer `(k,v)` shaped
  `(num_heads, seq_len, head_dim)` by looping token positions and stacking. This
  is the **contiguous-gather bridge** to stock HF attention. The engine's
  `_assemble_batched_cache` left-pads these into a batched `DynamicCache`.

**Authoritative state:** `PagedKVCache` (`_k_blocks`, `_v_blocks`,
`_block_tables`, `_seq_lengths`, `_block_owner`, `_free_blocks`).

**Temporary representations:** the gathered contiguous `(heads, seq, dim)`
tensors and the left-padded `DynamicCache` built each decode step in
`engine._assemble_batched_cache`; the typed `KVStateRef`/`SequenceView`
(references, hold no tensors). These are derived and disposable.

**Confirmed: `PagedKVCache` remains the physical source of truth.** Phase 4 must
not introduce a second authoritative KV store. All sharing/refcount/COW state
must live in (or alongside) `PagedKVCache` and reference the same tensors.

---

## C. Prefix-Sharing Feasibility

**Feasible for full, complete, immutable prefix blocks.** For
`A=[A,B,C,D,E]` and `B=[A,B,C,D,F]` with `block_size=4`:
`[A,B,C,D]` fills exactly one complete block. That block, once written by
prefill, is never mutated for the rest of A's or B's life (KV of existing
positions is immutable; only new tokens append forward). So both sequences can
map logical block 0 → the *same* physical block, provided we can guarantee it is
never mutated in place. The divergent token (`E` vs `F`) and everything after it
land in **private** blocks. This matches vLLM's automatic-prefix-caching model
at block granularity.

**Why it is safe here specifically:** attention is causal and gather is
read-only over stored positions. Two sequences that share physical block 7 for
positions 0..3 will each `gather()` those same positions and get identical KV —
which is *correct*, because the prompt tokens are identical. No sequence writes
into positions it did not itself extend.

### Minimum safe cache identity (key)

A raw string/token hash is **insufficient** — KV values depend on the model and
runtime geometry. The prefix-cache key MUST bind all of:

- **model identity** — `model_path` / repo id
- **model revision** — HF commit hash / snapshot revision if available (else a
  best-effort fingerprint of `config` + weights signature)
- **tokenizer identity** — tokenizer name/hash (token ids only meaningful under
  the same tokenizer)
- **token ids** — the exact prefix token id sequence for the block(s)
- **relevant model config** — `num_hidden_layers`, `num_key_value_heads`,
  `head_dim`, attention/rope settings that alter KV values (rope theta, sliding
  window, etc.)
- **dtype** — KV dtype (fp16 vs fp32 give different bytes)
- **device** — CPU vs CUDA (and index); KV tensors are device-resident
- **KV layout** — the `(block_size, num_heads, head_dim)` block geometry
- **cache block size**

**Recommendation:** compute a single immutable `CacheIdentity` value object once
at engine load (everything except token ids), and key entries by
`(cache_identity_fingerprint, block_token_ids_hash, block_index_in_prefix)` — or
equivalently a **hash chain** over block token-id tuples prefixed with the
identity fingerprint (see §F). Any mismatch in identity ⇒ cache is a different
namespace ⇒ no reuse (safe by construction).

---

## D. Proposed Block-Sharing / Ownership Model

Relax exclusive ownership to **reference-counted shared blocks**. Add to
`PagedKVCache` (the existing source of truth — no second store):

- `self._refcount: dict[int, int]` — physical_block_id → number of live
  references (active sequence references + one cache-index reference if resident).
- `self._shared: set[int]` — blocks with an active-reference contribution > 1,
  OR any block that is cache-resident and thus must be treated immutable. (A
  boolean derived from refcount + cache residency; can be computed, but a set is
  cheaper to consult on the write path.)
- `self._cache_resident: set[int]` — blocks currently pointed to by a
  prefix-cache entry (contributes a "cache reference").
- **Reverse map generalization:** `_block_owner` currently is
  `dict[int, (seq, logical)]` assuming one owner. For shared blocks we need
  `dict[int, set[(seq, logical)]]` **or** we keep a per-block "canonical
  content" descriptor and stop using `_block_owner` for shared blocks. Chosen
  approach (simplest correct, see §P): keep the *content* identity of a shared
  block in the cache index; keep per-sequence `_block_tables` as the authoritative
  "which physical block backs my logical slot i" map (many tables may point at
  the same physical id); replace the single-owner reverse map semantics with a
  refcount + an optional multi-owner debug map for tests.

**Concepts required:** reference count (mandatory), cache residency
(mandatory), immutable/shared flag (derived), and the distinction between an
**active reference** (a live sequence's block table points here) and a **cache
reference** (the prefix index points here). See §K for the exact accounting.

---

## E. Proposed Reference-Counting Semantics

`refcount[b]` = (number of live sequence block-tables containing `b`) +
(1 if `b` is cache-resident else 0).

**Increment conditions**
- On prefix **hit**: for each reused physical block, increment refcount and add
  `b` to the joining sequence's block table (map logical→`b`). +1 per joining
  sequence.
- On **cache insert** (a freshly prefilled complete block promoted into the
  prefix index): +1 for the cache reference.

**Decrement conditions**
- On sequence **free/evict/cancel/fail**: for each block in its table, −1. (This
  replaces the current unconditional "extend free list" in `free()`.)
- On **cache-entry eviction**: −1 for the cache reference.

**Zero-reference behavior**
- When `refcount[b]` reaches 0: `b` is truly unused → return to `_free_blocks`,
  drop from `_cache_resident`, `_shared`, and `_block_owner`. Only then may its
  tensor be overwritten.

**Cancellation behavior** — treated exactly like free: decrement each block in
the cancelled sequence's table; blocks with remaining refs survive for the other
sharer(s)/cache. (Current code frees unconditionally — MUST change to decrement.)

**Failure behavior** — same decrement semantics. A failed sequence releases its
references; shared blocks referenced by survivors are NOT freed.

**Eviction behavior** — cache eviction only drops the *cache* reference; if a
live sequence still references the block, refcount stays ≥ 1 and the block is
NOT freed (this is the core eviction-safety rule, §K).

**Double-release protection** — free/decrement must be **idempotent per
(sequence, block)**: a sequence's table is popped exactly once, so its
contribution is removed exactly once. Guard: never decrement below 0; assert in
debug builds. Freeing an unknown/already-freed sequence remains a no-op (as
today).

**Guarantee:** a physical block is freed **iff** refcount == 0, i.e. never while
any live sequence or the cache index still references it.

---

## F. Proposed Copy-on-Write Model

**Trigger:** COW fires when a sequence needs to **write** (append KV for a new
token, or otherwise mutate) into a physical block whose `refcount > 1` (shared)
**or** that is `cache_resident` (immutable-by-policy). In practice, with the
immutability rule (§H) that *shared prefix blocks are always complete and only
newly generated tokens are written*, the common case is: a sequence's new tokens
always go to **private** blocks, so COW at the block level is rarely needed for
the *shared prefix* itself. COW is still required for the boundary case where a
would-be-shared block is only *partially* full and a sequence must append into
it (we avoid this by only sharing complete blocks — see §G/§H).

**Exact COW procedure** (when a write targets a shared/immutable block `b` at
logical index `i` for sequence `S`):
1. Allocate a new private block `x` from `_free_blocks` (may require eviction of
   a zero-active cache block first, §J).
2. Copy KV contents `b → x` for **all layers**: for each layer copy
   `_k_blocks[layer][b] → _k_blocks[layer][x]` and same for V (a block-slice
   tensor copy, not per-token).
3. Update `S`'s block table: `table[i] = x`; set `_block_owner`/refcount for `x`
   to a single private reference.
4. Decrement `refcount[b]` (S no longer references it); if it reaches 0, free
   `b`.
5. Subsequent writes by `S` go to `x`, never touching `b`, so other sharers of
   `b` are unaffected.

**No free block available:** first attempt cache eviction (§J) to reclaim a
zero-active-reference cache block; if still none, COW **fails cleanly** →
`PagedKVCacheError` (capacity exhaustion), surfaced exactly like today's
allocation failure (worker marks the sequence failed, releases its refs,
`record_allocation_failure()`); no partial state left behind.

**Copy failure** (unexpected exception mid-copy): the target block `x` was
allocated but not yet linked into `S`'s table — return `x` to the free list,
leave `b` and all sharers untouched, re-raise as `PagedKVCacheError`. The invariant
"a shared block is never modified" holds because we copy *into* `x`, never *out
of* `b`.

**Reference-count changes:** `x`: +1 (S's private ref). `b`: −1 (S left). Cache
ref on `b` unchanged.

---

## G. Prefix Boundary — Which Prefixes Are Eligible

**Only complete, block-aligned prefixes are shareable.** With `block_size=4` and
tokens `[A,B,C,D,E,F]` → block0=`[A,B,C,D]` (complete), block1=`[E,F]` (partial,
2/4 slots).

- **block0** is eligible for sharing: it is full and, once prefilled, immutable.
- **block1 is NOT eligible**: it is a *partial* block that will be mutated as the
  sequence generates more tokens into its remaining slots. Sharing a partial
  mutable block would let one sequence's future writes corrupt another's view.

**Prefix-sharing boundary rule:** shareable prefix length =
`floor(matching_prefix_tokens / block_size) * block_size`, and only the
**complete** blocks within that region are shared. The final partial block (and
everything after the first divergent token) is always private.

Additional guard: two prompts share block `k` only if **all** token ids in that
block match (block-hash equality), not merely the overall prefix length.

---

## H. Immutability Rule

**Rule (chosen for simplicity + correctness):**
> A physical block that is cache-resident or referenced by more than one
> sequence is **immutable**. Newly generated tokens are **always written to
> private blocks** the writing sequence exclusively owns. Only complete blocks
> are ever shared.

- **What data is immutable:** the K/V tensor slots of a shared/cache-resident
  block (all `block_size` positions, all layers).
- **What triggers COW:** any attempted write into an immutable block (§F).
- **End of a shared block:** when a sequence has consumed all `block_size`
  positions of a shared block and needs a new position, it **allocates a fresh
  private block** for the next logical index — it does not mutate the shared one.
  (Growth already allocates a new block at the boundary in `ensure_capacity`;
  Phase 4 only needs to ensure the *new* block is private, which it naturally is.)
- **Newly generated tokens always receive private blocks:** yes.
- **Can partial blocks ever be shared:** no.

This rule means, in the common prefix-caching path, **COW on the shared prefix
is almost never triggered**, because divergence and generation always target
private blocks. COW remains implemented for correctness/safety, not as the hot
path.

---

## I. Proposed Prefix-Cache Index

**Chosen structure: block-level hash chain (vLLM-style), stored in a dict.**

- Key per cached block:
  `block_hash = H(cache_identity_fingerprint || parent_block_hash || tuple(block_token_ids))`.
  Chaining the parent hash makes the key encode the *entire* prefix up to and
  including this block, so identical block contents at different prefix positions
  don't collide semantically.
- Index: `dict[block_hash] -> physical_block_id` plus LRU metadata
  (`last_used_step`, and refcount lives in `PagedKVCache`).

Evaluation of alternatives:

| Structure | Lookup | Collision safety | Memory | Eviction | Verdict |
|---|---|---|---|---|---|
| Token-prefix string hash (whole prompt) | O(1) | ignores block granularity; no partial reuse | low | coarse | Rejected — can't share partial-prefix overlaps |
| **Block hash chain (dict)** | O(#blocks) walk | strong (chained, identity-prefixed) | one entry/block | integrates with LRU + refcount | **Chosen** |
| Trie over token ids | O(prefix len) | strong | higher (nodes) | complex | Overkill for Phase 4 |

The hash chain gives per-block reuse, natural prefix matching (walk blocks while
hashes hit), and clean integration with refcount + LRU. **Collision safety:** use
a cryptographic-strength hash (e.g. blake2b truncated) and, in debug/verify mode,
confirm the stored block's token ids equal the lookup's token ids before reuse
(defense against hash collision → wrong KV). **Model/tokenizer identity** is
folded into the fingerprint so cross-model reuse is structurally impossible.

---

## J. Proposed Eviction Model

Distinguish three reference notions (§K formalizes):
- **ACTIVE reference:** a live sequence's block table points at the block.
- **CACHE reference:** the prefix index points at the block.
- **TOTAL reference:** `refcount = ACTIVE + CACHE`.

**Evictable set = cache-resident blocks with zero ACTIVE references**
(i.e. `refcount == 1` and that 1 is the cache reference). These hold reusable
prefix KV but no live sequence needs them right now.

**Policy: LRU over the evictable set.** Justified: prefix reuse exhibits
temporal locality (bursts of similar prompts), LRU is O(1) amortized with a
recency field, and it is the documented default vLLM uses. We start with LRU and
add nothing more complex without measured evidence.

**Trigger:** eviction runs lazily, only when an allocation (prefill growth or
COW) cannot find a free block. Reclaim LRU evictable cache blocks (drop cache
ref → refcount 0 → free) until enough blocks exist or the evictable set is empty.

---

## K. Required Invariants (Formal, Phase 4)

Restating the mandated invariants in terms of the proposed state:

1. **No block freed while referenced.** `free(b)` only when `refcount[b] == 0`.
2. **Every sequence mapping points to an allocated block.** Every id in any
   `_block_tables[seq]` has `refcount ≥ 1` and is not in `_free_blocks`.
3. **Every cache entry points to a valid block.** For every `block_hash → b` in
   the index, `b ∉ _free_blocks` and `b ∈ _cache_resident` and its cache ref is
   counted in `refcount[b]`.
4. **Refcounts equal actual references.** For all `b`:
   `refcount[b] == (#sequences whose table contains b) + (1 if b in _cache_resident else 0)`.
5. **COW never modifies a shared block.** Writes to an immutable block first copy
   to a private block; the original is never written in place.
6. **Eviction never removes active KV.** A block with ACTIVE references (its
   `refcount > cache_ref_count`) is never evicted/freed by the cache.
7. **Released blocks unreachable via cache.** When `refcount` hits 0, the block
   is removed from the prefix index, `_cache_resident`, and `_block_owner` in the
   same critical section before returning to the free list.
8. **Conservation (generalized).**
   `len(free_blocks) + len(distinct blocks with refcount > 0) == num_blocks`.
   (Note: the *old* invariant `free + sum(len(table)) == num_blocks` is FALSE
   under sharing because one physical block may appear in several tables; it must
   be replaced by this distinct-block form. This is the invariant most at risk of
   silent breakage — see §O and §P.)
9. **No cross-sequence token leakage.** A sequence only ever *reads* (gathers)
   positions it owns or shares; shared positions hold identical prompt KV, so no
   sequence observes another's *generated* tokens (generated tokens always live
   in private blocks).
10. **Shared prefix KV is immutable** (§H).

---

## L. Failure Modes and the Invariant Each Must Preserve

| Failure scenario | Invariant that must hold |
|---|---|
| Allocation failure during COW | No partial link: target block returned to free list; original + sharers untouched (I5, I8). Surfaced as `PagedKVCacheError`. |
| Cache index corruption (stale/dangling entry) | I3, I7: an entry may only point to a block with a counted cache ref; on free the entry is removed atomically. Verify-on-reuse (token-id check) guards hash collisions. |
| Reference-count mismatch | I4: refcount recomputable from tables + residency; debug asserts; never decrement below 0. |
| Sequence cancellation while sharing | I1, I6: decrement only; block survives for other sharers/cache. |
| Sequence failure while sharing | Same as cancellation (decrement, not unconditional free). |
| Eviction during active decode | I6: active-referenced blocks are not in the evictable set. |
| Stale prefix entry (block reused/overwritten) | I7: on free, entry removed before block reuse; a freed block can never be reached through the index. |
| Model/tokenizer/dtype/device/block-size mismatch | Cache identity fingerprint differs ⇒ different namespace ⇒ structurally no reuse (§C, §I). |

---

## M. Proposed Implementation Order

The mandated order (4A refcount → 4B shared blocks → 4C index → 4D COW → 4E
eviction → 4F scheduler/worker → 4G metrics/stress) is **largely correct** for
this codebase, with two adjustments justified by what I traced:

- **Insert a Step 4A-pre: reconcile/clarify the dual allocator.** Before touching
  physical refcounts, decide the relationship between `KVCacheManager`
  (accounting) and `PagedKVCache` (physical). Prefix reuse reduces *physical* new
  allocation but the Scheduler admits using `KVCacheManager`. If we don't address
  this, admission accounting and physical reality diverge further. Minimum: make
  admission query the physical cache's projected requirement (or make
  `KVCacheManager` a thin view over `PagedKVCache` free count). This is design +
  documentation in Step 0 follow-up, small code later.
- **Do 4D (COW) conceptually together with 4B**, because the immutability rule
  (§H) makes COW the *safety backstop* for sharing; shipping sharing without COW
  would be unsafe. Implement refcount (4A), then shared blocks **with** the COW
  guard (4B+4D fused), then index (4C), then eviction (4E), then integration
  (4F), then metrics/stress (4G).

Recommended concrete order:
1. **4A** Refcounted ownership inside `PagedKVCache`: add `_refcount`,
   generalize `free`→decrement, generalize the reverse map and the conservation
   invariant (§K.8). Keep exclusive behavior identical when nothing is shared
   (refcount 1 everywhere) so all Phase 1–3 tests still pass unchanged.
2. **4B+4D** Shared immutable prefix blocks + COW guard on any write to a shared
   block. Add `share_block`, `copy_on_write` primitives.
3. **4C** Prefix-cache index (hash chain) + cache identity fingerprint.
4. **4E** LRU eviction of zero-active cache blocks, triggered on allocation
   pressure.
5. **4F** Scheduler/WorkerLoop integration (see §H/§I integration points below).
6. **4G** Metrics + stress/property tests.

**Why not strictly sequential 4B then 4D:** sharing without COW violates
invariant I5/I10 the moment a shared sequence writes. They must land together.

---

## N. Complete Future Phase 4 Test Matrix

All tests inspect **real physical KV storage** (`physical_block_view`,
`storage_data_ptr`, `gather`, `ownership_map`, `_refcount`) — never
integer-only bookkeeping. Model-dependent cases are `@pytest.mark.model`;
pure-cache cases run without a model like `test_paged_kv_physical_phase2.py`.

Pure-cache (no model):
1. Identical prefix → one shared physical block; both tables point at same id;
   `gather` for both returns identical KV read from that block.
2. Different suffix after shared prefix → shared block id identical, divergent
   blocks distinct.
3. N sequences share one prefix → refcount == N (+1 if cache-resident).
4. Shared-block refcount increments on each join.
5. Final reference release → block returns to free list exactly when refcount 0,
   not before.
6. COW: write into a shared block copies to a new private block; original bytes
   unchanged (verify via `physical_block_view`); sharer unaffected.
7. COW under fragmentation (free/realloc first) → correct new block, correct
   copied contents.
8. COW under capacity pressure with no free block → triggers eviction; if still
   none, clean `PagedKVCacheError`, no partial state, invariant intact.
9. Eviction of an unused (zero-active) cache block reclaims it and updates index.
10. Refusal to evict an active-referenced block (assert it survives eviction pass).
11. Cancellation of one sharer → block survives for the other; no leak.
12. Failure of one sharer → same.
13. Completion of one sharer → same.
14. Survivor correctness: after a co-sharer leaves, survivor still gathers exact
    KV from the shared block.
15. Stale cache prevention: freed block never reachable via index; index entry
    removed atomically.
16. Model identity mismatch → different fingerprint → no reuse.
17. Tokenizer mismatch → no reuse.
18. dtype mismatch → no reuse.
19. Device mismatch → no reuse.
20. Block-size mismatch → no reuse.
21. Deterministic output equivalence: a request served *with* prefix reuse
    produces byte-identical tokens to the same request served *without* reuse and
    to HF greedy (extends the Phase 3 live-CB reference test).
22. Physical KV correctness: shared-prefix positions gathered by two sequences
    equal each other and equal the single-sequence prefill KV.
23. Continuous-batching compatibility: prefix reuse under the live WorkerLoop
    (`step_once`) with mixed join/leave; `assert_kv_invariant` generalized to the
    refcount conservation form (§K.8) holds at every step; no leak at the end.
24. Conservation invariant (generalized) holds through
    ALLOCATE→SHARE→COW→GROW→EVICT→RELEASE→REUSE.
25. Double-release / double-decrement protection (idempotent per sequence).

Model-marked (extend existing suites, do not replace):
- Prefix-reuse equivalence vs `test_live_continuous_batching_phase3` reference.
- Lifecycle hardening with sharing added to
  `test_lifecycle_hardening_phase4.assert_kv_invariant` (generalized form).

---

## O. Risks and Tradeoffs

1. **The two-allocator split is the biggest risk.** Prefix reuse is a *physical*
   optimization, but admission control uses the *accounting* `KVCacheManager`,
   which has no notion of shared/reused blocks. If we add sharing physically but
   leave admission counting full per-sequence requirements, the Scheduler will
   over- or under-estimate capacity. Must be reconciled (§M step 0-pre).
2. **The conservation invariant changes shape.** `free + sum(len(table)) ==
   num_blocks` is asserted in multiple tests (`test_conservation_...`,
   `assert_kv_invariant`) and is *false* under sharing. These asserts must be
   migrated to the distinct-block form (§K.8) carefully; a wrong migration would
   hide real leaks. This is delicate — the current tests are a strength we must
   preserve, not delete.
3. **Reverse map (`_block_owner`) single-owner assumption** is used by
   `owner_of`/`logical_index_of` and by Phase 2 tests. Generalizing it to
   multi-owner (or redefining "owner" for shared blocks) risks breaking those
   introspection tests. Prefer additive API (`refcount_of`, `sharers_of`) and
   keep `owner_of` meaningful for private blocks.
4. **Correctness of shared KV depends on left-padding + position_ids** already in
   `decode_step`/`_run_prefill`. Sharing must not change how positions map; since
   shared positions are the *same* absolute positions (prefix), this holds — but
   any future right-padding change would break it. Note the coupling.
5. **Hash collision → wrong KV** is a silent-corruption risk. Mitigate with a
   strong hash + verify-on-reuse token-id comparison (cost: storing block token
   ids alongside the entry). Tradeoff: extra memory per cache entry; worth it.
6. **CPU-only environment** limits realistic prefix-reuse throughput measurement.
   Phase 4 correctness is fully testable on CPU (gpt2); performance numbers are
   NOT (consistent with the project's honesty policy — no fabricated GPU numbers).
7. **Thread-safety:** all new state must live under the existing `PagedKVCache._lock`
   (RLock). COW copies tensors under the lock — potential contention, but decode
   is already serialized through the single WorkerLoop thread, so contention is
   low. Do not add a second lock (deadlock risk).

**Honest disproportionality check:** Prefix caching here is *feasible without
unsafe architectural surgery* because (a) `PagedKVCache` is already the single
physical source of truth, (b) blocks are already immutable-in-practice for
existing positions, and (c) the gather bridge is read-only. The only genuinely
invasive change is generalizing the ownership/conservation model from
exclusive to refcounted — which is contained within `PagedKVCache` plus a
handful of test assertions. I do **not** recommend touching the HF attention
path or the gather bridge. If, during 4A, generalizing the conservation
invariant proves to destabilize the Phase 1–3 test guarantees, we should stop
and reassess rather than weaken those tests.

---

## P. Already Correct — Must NOT Be Rewritten

- **`PagedKVCache` as the physical source of truth**, its dense per-layer tensor
  layout, and the deliberate absence of a `Page` object. Sharing/refcount must be
  *added inside* it, not replace it.
- **The gather/contiguous-bridge** (`gather`, `_assemble_batched_cache`) and the
  left-padding + explicit `position_ids` correctness machinery in
  `_run_prefill`/`decode_step`. Do not touch — it is what makes output
  HF-equivalent.
- **Idempotent, single terminal path** for cancel/fail/complete via
  `Sequence.mark_cancelled` (FINISHED + flag) and the `Scheduler.step` eviction
  pass calling `on_evict`. Phase 4 sharing must reuse this exact path (decrement
  instead of unconditional free), not add a second release path.
- **The `on_evict` wiring** (Scheduler → `engine.evict_kv_cache` →
  `PagedKVCache.free`). Keep it; change only what `free` does internally
  (decrement vs unconditional return).
- **The typed read-only projection layer** (`runtime_contract.py`:
  `KVStateRef`, `SequenceView`, protocols). It holds no tensors and shadows no
  state; extend with derived views if needed, don't duplicate state.
- **The metrics registry pattern** (single `REGISTRY`, per-step precise
  counters, single-observer discipline in `record_completion`). New Phase 4
  metrics go into the SAME registry (§below), following the existing
  double-count-avoidance discipline.
- **The existing physical-KV test methodology** (inspect real storage, known
  fill values, cross-sequence isolation, conservation invariant). This is a
  major asset; Phase 4 tests extend it. The *only* change is generalizing the
  conservation assertion for sharing — done additively, keeping the exclusive
  form valid when nothing is shared.

---

## Metrics required later (design only — not implemented in Step 0)

Added to the existing `REGISTRY` following current conventions:
- `inferna_prefix_lookup_total` (attempts)
- `inferna_prefix_hits_total`, `inferna_prefix_misses_total`
- `inferna_shared_blocks` (gauge)
- `inferna_cow_events_total`
- `inferna_cache_evictions_total`
- `inferna_cache_evictions_blocked_active_total`
- `inferna_prefix_cache_utilization` (gauge)
- `inferna_kv_blocks_reused_total`, and continue using
  `inferna_kv_blocks_allocated_total` for newly allocated blocks.

---

## Scheduler & WorkerLoop integration points (design only)

- **Scheduler (admission):** prefix reuse reduces the *new* physical blocks a
  request needs. Future integration: compute `new_blocks_needed = total_blocks -
  reusable_prefix_blocks` and admit against that, reconciling with the
  accounting allocator (§M step 0-pre, §O risk 1). **No Scheduler code changed in
  Step 0.**
- **WorkerLoop / prefill (the integration point):** prefix lookup must happen
  **after tokenization, after admission, before/at prefill KV allocation** — i.e.
  inside the prefill path where `to_prefill` sequences currently get
  `paged_cache.allocate(seq.id, 0)` then `prefill_logits`. The minimum
  integration point is a new step *before* the prefill forward: look up the
  longest cached block-aligned prefix for the sequence's prompt tokens, map those
  logical blocks to the shared physical blocks (incrementing refcount), and run
  prefill only over the *uncached suffix* (feeding the shared prefix KV via the
  existing gather/assemble path). This keeps the forward pass and gather bridge
  unchanged. **No WorkerLoop code changed in Step 0.**

---

## Step 0 Report Summary (A–P index)

A. Ownership: exclusive single-owner in `PagedKVCache` via `_block_tables` +
`_block_owner` + `_free_blocks`; a **separate** accounting allocator
`KVCacheManager` drives admission. Release is unconditional idempotent free.
B. Storage: dense per-layer `(num_blocks, block_size, num_heads, head_dim)` K/V
tensors, pre-allocated once; `PagedKVCache` is the confirmed source of truth.
C. Feasibility: YES for complete, block-aligned, immutable prefixes; cache key
must bind model+revision+tokenizer+config+dtype+device+layout+block_size+token
ids.
D. Sharing model: refcount + cache-residency + derived shared flag, inside
`PagedKVCache`.
E. Refcount: `active_refs + cache_ref`; increment on hit/insert, decrement on
free/cancel/fail/evict; free iff 0; idempotent per (seq, block).
F. COW: copy shared block to a private block on write; original never mutated;
clean failure on exhaustion.
G. Boundary: only complete blocks shared; partial final block always private.
H. Immutability: shared/cache-resident blocks immutable; generated tokens always
private; COW is the safety backstop.
I. Index: block-level hash chain (identity-fingerprint + parent-hash + block
token ids), dict-backed, LRU metadata, verify-on-reuse.
J. Eviction: LRU over zero-active cache-resident blocks, lazy on allocation
pressure.
K. Invariants: 10 formal invariants; conservation generalized to distinct
referenced blocks.
L. Failure modes: table mapping each scenario to the invariant it must preserve.
M. Order: 4A refcount → 4B+4D shared+COW (fused) → 4C index → 4E eviction → 4F
integration → 4G metrics/stress, plus a 0-pre allocator-reconciliation task.
N. Test matrix: 25 pure-cache cases + model-marked equivalence/lifecycle
extensions, all inspecting real physical storage.
O. Risks: dual-allocator divergence (top risk), conservation-invariant reshape,
single-owner reverse-map assumption, hash-collision corruption, CPU-only perf.
P. Do NOT rewrite: physical source-of-truth + layout, gather/left-pad bridge,
single terminal/`on_evict` release path, typed projection layer, metrics
discipline, existing physical-KV test methodology.

**Honest bottom line:** Prefix caching is feasible in this codebase without
touching the model/attention path, because `PagedKVCache` is already the single
physical source of truth and existing positions are already effectively
immutable. The one non-trivial, must-get-right change is generalizing exclusive
ownership to reference counting (and the conservation invariant with it),
contained within `PagedKVCache` and a small set of test assertions. The dual
allocator (`KVCacheManager` vs `PagedKVCache`) must be reconciled or admission
accounting will drift. No unsafe or disproportionate surgery is required.

**STOP — awaiting approval before any Phase 4 implementation.**
