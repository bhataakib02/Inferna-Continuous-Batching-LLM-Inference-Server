# Phase 4E — Prefix Cache Residency & LRU Eviction: Design

**Status:** design + implementation contract for Phase 4E. Scope: give the
Phase 4C prefix index an INDEPENDENT cache residency reference so cached prefix
blocks outlive their creating sequences, plus true LRU eviction of inactive
cache-resident blocks. NO TTL/LFU/ARC/2Q, NO external/distributed/disk cache, NO
scheduler redesign, NO GPU/vLLM/Phase-5 work.

`PagedKVCache` remains the SOLE physical allocator; there is ONE authoritative
physical `_refcount`.

---

## Ownership model
Two logical ownership sources, ONE physical refcount:
```
refcount(b) = active_sequence_references(b) + cache_residency_reference(b)
```
- `active_sequence_references(b)` = number of `_block_tables` entries containing b.
- `cache_residency_reference(b)` = 1 if `b ∈ _cache_resident` else 0.

Physical allocation stays exclusively in `PagedKVCache`.

## Cache reference model (§3, §18)
ONE cache residency reference per resident physical block (never per prefix key).
State added to `PagedKVCache`:
- `_cache_resident: set[int]` — blocks currently holding the single cache ref.
- `_lru: OrderedDict[int, None]` — recency of cache-resident blocks; front = LRU,
  end = MRU. Keyed by PHYSICAL BLOCK ID (residency is per-block).
- `_prefix_index` / `_block_to_prefix_keys` (from 4C) — multiple keys may alias
  one block; they do NOT each add a cache ref.
- stats counters: `_cache_hits`, `_cache_misses`, `_cache_evictions`.

Internal API:
- `_retain_cache_block(b)`: if `b ∉ _cache_resident`, add it, `_retain_block(b)`
  (refcount +1), insert into `_lru` as MRU. Idempotent (already resident → no-op
  except LRU touch).
- `_release_cache_block(b)`: if `b ∈ _cache_resident`, remove it, drop from
  `_lru`, `_release_block(b)` (refcount −1, reclaimed if it hits 0).
- `_touch_lru(b)`: move b to MRU (used on cache hit / re-register).

## Prefix registration (§4, §5, §6)
`register_prefix(seq, tokens)`: for each complete written block:
1. validate block allocated (refcount ≥ 1) and complete,
2. map key → block in `_prefix_index` + `_block_to_prefix_keys`,
3. acquire ONE cache residency ref for the block via `_retain_cache_block`
   (refcount += 1) IF the block is not already cache-resident,
4. touch LRU to MRU.
- Idempotent: re-registering the same key→block adds NO second cache ref (the
  block is already resident; only LRU is touched).
- Replacement (key P currently → X, new register P → Y): remove P from X's key
  set; if X has no remaining keys, release X's cache ref; add P → Y and retain
  Y's cache ref. Only valid complete immutable Y permitted.

## Cache hit (§9) / lookup promotion (§8, §21)
`lookup_prefix(tokens)` returns the longest matching complete prefix and, on a
hit, promotes each matched block to MRU (records a hit). `discover_and_share_prefix`
adds an ACTIVE sequence reference to each matched block (via `_share_block`,
refcount += 1) and promotes MRU; the cache ref REMAINS. A hit does not transfer
ownership; it adds a second (sequence) reference. Miss → no LRU/cache mutation,
records a miss.

## Cache miss (§10)
Lookup returns `[]`; normal allocation path; no cache/LRU change; miss counted.

## Eviction (§11, §13, §14)
A block is EVICTABLE iff it is cache-resident AND has zero active sequence
references (i.e. `refcount(b) == 1` and that 1 is the cache ref). The cache never
evicts an active block.
- `evict_lru() -> int | None`: find the LRU-most cache-resident block with zero
  active refs (skip active ones, keeping their LRU position), remove all its
  prefix-index keys + LRU entry, `_release_cache_block` (→ refcount 0 → reclaimed
  to free pool). Returns the evicted block id, or None if none evictable.
- `evict_until_free(n) -> int`: repeatedly `evict_lru()` until
  `free_blocks() >= n` or nothing evictable; returns number evicted.

## Reclaimable blocks (§12)
`reclaimable_blocks()` now returns the count of cache-resident blocks with zero
active sequence references (eviction-eligible). Distinct from `free_blocks()`
(blocks in the free pool). `KVCapacityView.can_admit` already treats
`free + reclaimable` as available capacity (Step 4A-pre) — this now becomes
non-zero and meaningful.

## Allocation pressure (§15, §24, §25)
`allocate(seq, n)`: if the free pool cannot satisfy `n`, attempt
`evict_until_free(n)` (evict inactive LRU cache blocks), then retry. If still
insufficient (no evictable blocks), raise the existing `PagedKVCacheError`. This
is the ONLY place eviction is auto-triggered; it does not evict when the pool
already has capacity. Scheduler semantics unchanged.

## COW interaction (§16, §17)
Unchanged from 4D: COW copies a shared block to a private one; the cache ref stays
on the ORIGINAL block (X keeps residency + its index keys). The COW copy Y is a
private mutated block and is NEVER auto-registered. If X's active refs later reach
0 it stays resident (cache ref) until LRU eviction.

## Aliasing (§18, §19, §20)
Multiple keys may map to one block; there is still exactly ONE cache ref for that
block. Eviction operates on the PHYSICAL BLOCK: evicting removes ALL of the
block's prefix keys and the single cache ref together. A per-key "evict P1"
removes only that key's mapping; the block's cache ref is released only when its
LAST key is removed (so P1→X, P2→X: removing P1 keeps X resident via P2; removing
P2 releases X). No dangling index entries; no dangling LRU entries.

## Reset (§27)
`reset()` additionally clears `_cache_resident`, `_lru`, and the stats counters;
existing guarantees preserved. After reset: free == num_blocks, refcount/owner/
index empty, LRU empty, `reclaimable_blocks() == 0`.

## Failure safety (§28)
All mutations under `_lock`. Registration acquiring a cache ref is atomic with
index insertion. Eviction removes keys + LRU + cache ref + reclaim in one locked
section; if the LRU-most candidate is active it is skipped (not evicted), never
leaving a half-evicted state.

## Concurrency (§29)
The existing `_lock` (`RLock`) guards lookup+validate, cache-hit retain, LRU
promotion, registration, cache-ref release, eviction, and reclamation. A lookup
that returns a block and then attaches it does so within `discover_and_share_prefix`
(single locked op); concurrent eviction cannot free a block mid-attach because
attach and evict both hold the lock, and a block with an active ref is not
evictable.

## Statistics (§26)
`cache_stats()` returns: `entries` (prefix keys), `resident_blocks`
(`len(_cache_resident)`), `active_references` (sum of active seq refs over
resident blocks), `reclaimable_blocks`, `hits`, `misses`, `evictions`.

## Refcount formula recap (invariant)
For every block b: `refcount(b) == active_seq_refs(b) + (1 if b in _cache_resident else 0)`.
Free block: refcount 0, not resident, no index key, no LRU entry.

## Why TTL/LFU/ARC/2Q are NOT implemented
LRU is the approved, evidence-free-justified baseline (Step 0 §J). More complex
policies require measurement (Phase 5+) to justify and are out of scope.

## Migration to later hardening
Production hardening (metrics wiring into Prometheus, scheduler admission using
`reclaimable_blocks`, adaptive policies) builds on `evict_until_free`,
`reclaimable_blocks`, and `cache_stats` established here. Phase 5 is benchmarking,
kept separate.

## Backward-compatibility note (Phase 4C → 4E behavior change)
Phase 4C documented "the index holds NO independent reference; a block reaches
refcount 0 and is reclaimed when its sequences disappear, purging the index."
Phase 4E intentionally changes this: a registered block now holds a cache ref, so
it stays resident (refcount ≥ 1) after its sequences disappear, until evicted.
The Phase 4C tests that asserted "index entry purged when the sequence frees"
(`test_O_index_cleanup_on_reclaim`, `test_P`, `test_U_failure_cleanup`, part of
`test_V`, `test_X`, `test_AB`... where a *registered* block was freed) are updated
to the 4E semantics: after freeing the creating sequence the block remains
cache-resident until eviction; explicit eviction (or reset) then reclaims it. The
non-registered reclamation path (a shared/COW block with no cache ref) is
unchanged. Every such change is documented in the updated test docstrings.
