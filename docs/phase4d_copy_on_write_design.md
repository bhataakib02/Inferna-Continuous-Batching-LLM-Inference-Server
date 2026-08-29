# Phase 4D — Copy-on-Write for Shared KV Blocks: Design

**Status:** design + implementation contract for Phase 4D. Scope: genuine COW for
shared physical KV blocks, replacing Phase 4B's shared-block-write rejection. NO
eviction, NO LRU/TTL/cache-replacement, NO second allocator.

`PagedKVCache` remains the SOLE physical allocator/owner; `_refcount` stays
authoritative; the Phase 4B/4C sharing + index machinery is reused unchanged.

---

## Why COW exists
Phase 4B made shared blocks read-only and rejected writes into them. That is safe
but blocks the case where a sequence sharing a prefix block must diverge (write)
within that block. COW resolves it: the writer gets a private copy, the other
sharers keep the original untouched.

## COW trigger
COW fires only when a write targets a physical block with `refcount > 1`. If
`refcount == 1` (private), the write proceeds directly — no allocation, no copy,
no refcount change. In the normal generation path, new tokens append into freshly
allocated PRIVATE blocks (a complete shared prefix is never written into), so COW
is not triggered; it is the correctness backstop for a write that lands in a
shared block.

## COW algorithm (`_copy_on_write_block(sequence_id, logical_index)`)
Under the existing `_lock`:
1. validate sequence + logical index; read `old = table[logical_index]`.
2. if `refcount(old) <= 1` → return `old` (private, no COW).
3. if pool has no free block → raise `PagedKVCacheError` (nothing changed).
4. reserve a new block `new = _free_blocks.pop()`.
5. copy ALL layers' K and V storage `old → new` (complete block copy). On copy
   failure, return `new` to the free list and re-raise (nothing else changed).
6. commit: `table[logical_index] = new`; set `_block_owner[new]`;
   `_retain_block(new)` (→1); `_release_block(old)` (→ refcount-1).
7. return `new`. The caller then writes into the private block.

No intermediate inconsistent state is observable (all under one lock).

## append integration
`append` computes the distinct pre-existing logical blocks its new tokens touch;
for each with `refcount > 1`, it calls `_copy_on_write_block` FIRST (before
`ensure_capacity` grows the table), then writes. COW-before-grow makes a capacity
failure during COW leave the table/refcounts/KV unchanged. Newly allocated suffix
blocks are always private (refcount 1) — never COW'd.

## Complete K/V copy
COW copies the ENTIRE physical block (all `block_size` slots, every layer, K and
V) via `tensor[new].copy_(tensor[old])`. The new block initially equals the old
block's data; the mutation happens afterward, only in the private copy.

## Physical/storage identity
Before COW: writer and other sharer share the SAME block id and storage. After
COW: writer's block id differs and its K/V storage `data_ptr` differs. Not a view
over the old block — a genuinely different physical block. Tests assert block id,
`data_ptr`, and values.

## Data isolation (central correctness property)
After COW + mutation: the writer sees the mutated data in its private block; every
other sharer sees the original block's original data, unchanged.

## Refcount transitions
`X` shared (2). Writer COWs: `X → 1`, `Y → 1`. Further writes by the writer to `Y`
(now private) do NOT COW. Multi-sharer: `X=3` → writer1 COW → `X=2, Y=1` → writer2
COW → `X=1, Z=1`. Frees drive blocks to 0 → reclaimed. No negative counts, no
duplicate free entries.

## Capacity behavior
COW consumes ONE new physical block (`free = N → N-1`); the old block stays
allocated while other sharers reference it. If no free block exists, COW fails
cleanly with `PagedKVCacheError` and NOTHING changes (writer still on the shared
block, refcount unchanged, data intact, no leak, no free-list corruption).

## Failure semantics (transactional)
- allocation failure (pool empty): raise before any mutation; nothing changes.
- copy failure: reserved block returned to free list; table/refcounts untouched.
- The commit step (swap + retain + release) is a pure metadata sequence under the
  lock with no failure point after the copy succeeds.

## Prefix index interaction (critical)
COW does NOT touch the prefix index. The index keeps pointing at the ORIGINAL
block (which still holds the canonical immutable prefix for the remaining
sharers). The COW copy is a mutated/private block and is NEVER registered.
If the original block is later reclaimed (all its owners gone), its index entry is
purged by the existing reclamation cleanup (Phase 4C). A COW block only becomes
indexed if a caller explicitly registers a complete immutable prefix for it — the
normal COW write path never does.

## Partial-block behavior
COW is triggered by an actual write targeting a shared block, not by every append.
Appending beyond a complete shared prefix allocates a NEW private block (no COW).
Only when a write lands inside a still-shared block does COW occur.

## Multi-sharer / successive writes
Each distinct writer that mutates the shared block gets its own private copy
(distinct physical ids). Once a writer holds a private block (refcount 1),
subsequent writes to it do not COW again.

## Concurrency
All of inspect-refcount / allocate / copy / swap / release happens under the
single existing `_lock` (`RLock`), so the sequence is atomic w.r.t. `free`/
`_release_block`. The races (writer COWs after a concurrent release; old block
freed prematurely) cannot occur: the whole COW runs in one locked section, and
`free`/release also take the lock. No new locking.

## Why eviction is still NOT implemented
Eviction (4E) adds an independent cache reference + LRU reclaim of zero-active
cache-resident blocks. COW does not need it; the prefix index still holds no
independent reference (blocks live via active ownership only). No eviction code
is added here.

## Migration to Phase 4E
4E gives index entries an independent cache reference (+1 refcount) so a block can
outlive its sequences as cache-resident, and adds LRU reclaim of zero-active
cache-resident blocks (`reclaimable_blocks()` becomes non-zero, driven by the
index). COW is orthogonal and unchanged by that.
