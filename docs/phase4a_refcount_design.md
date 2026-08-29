# Phase 4A — Reference-Counted Physical KV Block Ownership: Design

**Status:** design + implementation contract for Phase 4A. Scope is STRICTLY
reference counting on physical blocks inside `PagedKVCache`. NO prefix caching,
NO sharing, NO copy-on-write, NO eviction, NO scheduler changes.

`PagedKVCache` remains the single physical source of truth (verified
READY_FOR_PHASE_4A). Reference counting is metadata layered onto the existing
allocator — it does not replace it, does not add a second allocator, and does
not add a second physical block namespace.

---

## 1. Current ownership model (audited from code, pre-4A)

State inside `PagedKVCache` (`src/kv_cache/paged_cache.py`):

| Field | Type | Role |
|---|---|---|
| `_k_blocks` / `_v_blocks` | `list[Tensor]` `(num_blocks, block_size, num_heads, head_dim)` per layer | physical K/V storage, pre-allocated once |
| `_free_blocks` | `list[int]` (LIFO) | the one physical free list |
| `_block_tables` | `dict[seq_id, list[int]]` | **authoritative** sequence → ordered physical block ids (logical index = position) |
| `_block_owner` | `dict[block_id, (seq_id, logical_index)]` | reverse map, single-owner, kept in lockstep with `_block_tables` |
| `_seq_lengths` | `dict[seq_id, int]` | tokens written per sequence |
| `_lock` | `threading.RLock` | guards all mutations |

Lifecycle (exact):
- `allocate(seq, n)`: pop `n` from `_free_blocks` → extend `_block_tables[seq]` →
  set `_block_owner[b] = (seq, logical)` for each. Raises `PagedKVCacheError` on
  exhaustion (checked before any pop, so failure leaves state unchanged).
- `ensure_capacity(seq, n_tokens)`: computes needed blocks; calls `allocate` for
  the delta. Used by `append` (write path) to grow.
- `append(seq, layer_kv)`: grows via `ensure_capacity`, writes KV into physical
  slots, advances `_seq_lengths`. Metadata untouched except growth.
- `free(seq)`: pop `_block_tables[seq]` (idempotent no-op if absent) → pop each
  block from `_block_owner` → `extend` `_free_blocks`. Unconditional return.
- `reset()`: clear all maps, rebuild `_free_blocks`.
- `ownership_map()`: copy of `_block_owner` (used by tests).

Conservation invariant (enforced by existing tests):
`len(_free_blocks) + sum(len(t) for t in _block_tables.values()) == num_blocks`
and `len(_block_owner) == num_blocks - len(_free_blocks)`.

**Key fact:** exactly one sequence owns each allocated block today
(`_block_owner` is single-valued; `free` returns every block unconditionally).

---

## 2. Proposed Phase 4A model

Add ONE field: `_refcount: dict[int, int]` mapping `physical_block_id ->
reference_count`, maintained in lockstep with `_block_tables`/`_block_owner`
under the existing `_lock`.

Semantics for Phase 4A (no sharing yet):
- On allocation of a block: `refcount[b] = 1`.
- On sequence release: decrement each of its blocks by 1. In Phase 4A every
  block has exactly one referencing sequence, so `1 → 0`, then the block returns
  to `_free_blocks` and all metadata for it is dropped.
- A free block has `refcount == 0` (represented by ABSENCE from `_refcount`, i.e.
  `refcount_of(b) == 0` for any block not currently allocated).

The reference count is the count of **referencing sequence block-table entries**
for that physical block. In Phase 4A that is always 0 (free) or 1 (allocated).
The abstraction is future-proof: Phase 4B/4C sharing will raise it above 1 and a
cache reference will add one more; Phase 4E eviction will free at 0. None of that
is implemented now.

### Ownership map (Section 4 requirement)
`_block_owner` is NOT renamed or converted to an owners-set. It keeps its exact
current single-owner meaning (block → its allocating sequence + logical index).
The *reference count* is the new, separate concept that permits future multiple
references without prematurely building an owners-set. This is the smallest safe
change: physical-allocation existence (`_block_owner` present) is distinct from
reference count (`_refcount[b] >= 1`). When Phase 4B introduces sharing, the
owners-set (or per-sequence attribution) is added then, driven by real need.

---

## 3. Reference-count invariants (enforced)

For every physical block id `b` in `[0, num_blocks)`:
1. `refcount_of(b) >= 0` always (never negative).
2. `b` free (in `_free_blocks`) ⇔ `refcount_of(b) == 0` and `b ∉ _block_owner`.
3. `b` allocated (in some `_block_tables[seq]`) ⇔ `refcount_of(b) >= 1` and
   `b ∈ _block_owner` and `b ∉ _free_blocks`.
4. No block is simultaneously free and allocated/referenced.
5. `refcount_of(b)` equals the number of sequence block-table entries referencing
   `b` (Phase 4A: 0 or 1).

Conservation (strengthened):
- `len(_free_blocks) + (#blocks with refcount >= 1) == num_blocks`.
- `#blocks with refcount == 0 == len(_free_blocks)`.
- `#blocks with refcount >= 1 == len(_block_owner) == num_blocks - len(_free_blocks)`.

---

## 4. Allocation
`allocate(seq, n)`:
1. capacity check (unchanged, fail-before-mutate),
2. pop `n` blocks from `_free_blocks`,
3. extend `_block_tables[seq]`, set `_block_owner`,
4. **set `_refcount[b] = 1`** for each newly allocated block (via `_retain_block`
   from 0 → 1).
No observable change for single-owner requests: same blocks, same table, same
owner map; only the new `_refcount` metadata is added.

## 5. Release
`free(seq)`:
1. pop `_block_tables[seq]` (idempotent no-op if absent),
2. for each block: **`_release_block(b)`** decrements `_refcount[b]` by 1; if it
   reaches 0, drop `_block_owner[b]`, drop `_refcount[b]`, and return `b` to
   `_free_blocks`; if it were > 0 (future sharing) the block stays allocated.
In Phase 4A every block goes 1 → 0, so behavior is byte-identical to today:
every block of the freed sequence returns to the pool.

## 6. Double release
Preserve the established **idempotent no-op** contract: `free(unknown_seq)` is a
no-op (as today). `_release_block` never decrements below 0 (guarded; a block not
in `_refcount` is treated as already-free and is a safe no-op, matching the
existing `_block_owner.pop(b, None)` tolerance). No controlled error is raised
for double-free because the project's established contract is idempotent no-op
(Phase 2 `test_10_double_free_is_idempotent`). This is preserved, not changed.

## 7. Failed allocation
`allocate` checks capacity before any pop, so a failed allocation raises
`PagedKVCacheError` with `_free_blocks`, `_block_owner`, `_refcount`, and
`_block_tables` all unchanged. No phantom refcount, no partial leak. (Explicit
test added.)

## 8. Terminal lifecycle
Completion / max-token / stop-token / cancellation / failure all route through
the existing single terminal path → scheduler eviction → `on_evict` →
`engine.evict_kv_cache` → `PagedKVCache.free`. Each frees the sequence's blocks
via `_release_block`, so every block reaches refcount 0 and returns to the pool.
Worker shutdown / engine reset: `reset()` clears `_refcount` too. No leak, no
double release.

## 9. Concurrency
All physical-cache mutation already occurs under `self._lock` (`RLock`). In the
running server, physical mutation happens only on the single `WorkerLoop` thread;
`_lock` additionally guards against any concurrent access (tests, metrics reads).
Reference-count mutation is performed **inside the same `_lock`-held critical
sections** as the corresponding `_free_blocks`/`_block_owner` mutations, so the
read-modify-write of `_refcount` is atomic w.r.t. other cache operations. The
race (two readers each seeing 1, both decrementing to -1) is impossible because
decrement happens under the lock and the block-table pop that authorizes the
decrement also happens under the same lock. No new locking architecture is
introduced.

## 10. API (smallest)
Internal: `_retain_block(b)` (0/absent → +1), `_release_block(b)` (−1, free at 0).
Introspection (read-only, mirrors existing `owner_of`/`ownership_map`):
`refcount_of(block_id) -> int`, `refcount_map() -> dict[int,int]`. No public
`share_prefix`/`lookup_prefix`/`cow_block`/`evict_block` — those are later phases.

## 11. Scheduler / KVCapacityView / KVCacheManager (unchanged)
No scheduler changes, no admission-semantics changes, no refcount methods on
`KVCapacityView`, `KVCacheManager` stays a thin adapter with no refcount table.
`reclaimable_blocks()` still returns 0. The scheduler remains unaware of refcounts.

## 12. Physical KV data
Reference counting is metadata only. K/V tensor contents, shapes, dtype, device,
block size, layers, heads, head_dim are untouched. All Phase 2 physical-KV tests
must continue to pass unchanged.

---

## Why sharing / COW / eviction are NOT implemented here
Phase 4A establishes the *counting foundation* only. Sharing requires a prefix
index + identity key (4C) and raises refcount above 1; COW (4D) is the write-time
safety backstop for shared blocks; eviction (4E) frees zero-active cache-resident
blocks. Building any of them now would violate the approved step boundary and add
unverified surface area. The refcount abstraction is deliberately future-proof so
those phases layer on without re-touching the allocator.

## Migration path to Phase 4B
4B introduces shared immutable prefix blocks: a second sequence's block table
points at an already-allocated physical block, and `_retain_block` raises its
refcount to 2 (and a per-block owners-set or attribution is added then). COW (4D)
copies a shared block to a private one on write. Eviction (4E) adds a cache
reference and frees at refcount 0. All build directly on the `_refcount` map and
`_retain_block`/`_release_block` primitives established here.
