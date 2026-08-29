# Phase 4B — Prefix Block Sharing: Design

**Status:** design + implementation contract for Phase 4B. Scope: genuine
physical KV block sharing between sequences (refcount > 1), full immutable blocks
only, with mutation of shared blocks REJECTED (no COW). NO copy-on-write, NO
eviction, NO LRU, NO persistent prefix cache, NO scheduler redesign.

`PagedKVCache` remains the single physical source of truth; `_refcount`
(Phase 4A) remains authoritative. Phase 4B raises refcount above 1 for genuinely
shared physical blocks — the KV tensors are never copied.

---

## 1. Current architecture (audited, post-4A)

`PagedKVCache` state (`src/kv_cache/paged_cache.py`):
- `_k_blocks`/`_v_blocks`: physical tensors `(num_blocks, block_size, heads, dim)`.
- `_free_blocks: list[int]`: the one free list.
- `_block_tables: dict[seq, list[int]]`: **authoritative** seq → ordered physical
  block ids (logical index = position).
- `_block_owner: dict[block_id, (seq, logical_index)]`: single-valued reverse map.
- `_refcount: dict[block_id, int]`: authoritative reference count (Phase 4A).
- `_seq_lengths: dict[seq, int]`: tokens written per sequence.
- `_lock: RLock`.

Write path: `append(seq, layer_kv)` → `ensure_capacity` (grows via `allocate`)
→ writes each new token into `_k_blocks[layer][block_id, slot]` at
`_physical_index(table, start+i)`, then advances `_seq_lengths`.

Release: `free(seq)` pops the table and `_release_block`s each block (1→0
reclaims). `reset()` clears all maps.

Refcount (4A): `allocate` sets 1; `_release_block` decrements, reclaims at 0;
`refcount_of`/`refcount_map`/`assert_refcount_invariants` introspection.

## 2. Sharing semantics

A shared block has `refcount >= 2` = the number of active sequence block-table
references. Transitions:
- `A→X` allocate: `refcount[X] = 1`.
- `B` shares `X`: `refcount[X] = 2` (B's table also lists X). No tensor copy.
- `free(A)`: `refcount[X] = 1`, X stays allocated.
- `free(B)`: `refcount[X] = 0`, X returns to `_free_blocks`.

Physical storage is never duplicated when a reference is added.

## 3. Ownership model extension (smallest correct change)

`_block_owner` is NOT converted to an owners-set. It keeps recording the
**canonical (first) allocator** of a physical block: `(seq, logical_index)` of the
sequence that originally allocated it. This preserves Phase 4A introspection
(`owner_of` = who physically allocated it) while the **reference count**
(`_refcount`) is the authoritative count of live references.

The authoritative seq → block mapping remains `_block_tables` (multiple tables
may list the same physical id under sharing). We do NOT add a second
sequence→block authority. The invariant becomes:

> `refcount_of(b)` == number of `_block_tables` entries whose list contains `b`.

`ownership_map()`/`owner_of()` retain their meaning (canonical allocator);
`sharers_of(b)` (new, read-only) reports the set of sequences currently
referencing `b` (derived from `_block_tables`), for tests/introspection.

## 4. Sharing API (smallest internal operation)

`share_prefix_blocks(source_seq, target_seq, n_blocks) -> list[int]`:
attach the first `n_blocks` COMPLETE physical blocks of `source_seq` to
`target_seq` (which must have no allocation yet, or be extended consistently).
Steps, all under `_lock`:
1. validate source exists and has >= n_blocks allocated,
2. validate each shared block is complete (full `block_size` tokens written) —
   only complete blocks may be shared (§7),
3. validate target has no conflicting allocation for those logical indices,
4. for each shared block: `_retain_block(b)` (refcount += 1) and append `b` to
   `target`'s block table at the matching logical index,
5. set the target's context length to `n_blocks * block_size` so its logical
   positions line up,
6. NO tensor copy — the same physical block id is referenced.

A lower-level `_share_block(block_id, target_seq, logical_index)` performs one
block's retain+attach; `share_prefix_blocks` composes it with rollback on failure.

## 5–6. Shared prefix creation & prefix identity (minimum, deterministic)

Phase 4B does NOT build a persistent prefix cache. It provides the minimum
mechanism to perform sharing safely and a deterministic identity to decide *how
many* complete prefix blocks two token sequences share:

`matching_complete_prefix_blocks(tokens_a, tokens_b, block_size) -> int` =
the number of leading COMPLETE blocks whose `block_size` token ids are pairwise
equal. Deterministic, pure, O(matched tokens). No `hash()` (process-randomized)
is used for identity; equality is by exact token-id comparison. (A deterministic
blake2b block-hash helper is provided for future 4C indexing but is NOT wired
into any persistent cache here.)

`share_matching_prefix(source_seq, target_seq, source_tokens, target_tokens)`:
compute `n = matching_complete_prefix_blocks(...)` then
`share_prefix_blocks(source_seq, target_seq, n)`. This shares only complete,
byte-identical prefix blocks.

## 7. Full blocks only

Only COMPLETE blocks (exactly `block_size` written tokens) are shareable. A
partial final block (e.g. `[5,6]` in a size-4 scheme) is never shared; it stays
private because future tokens will mutate it. `matching_complete_prefix_blocks`
uses `floor(matched_tokens / block_size)`; `share_prefix_blocks` verifies each
shared block is complete in the source (its logical index < source_full_blocks).

## 8. Shared-block immutability (mutation rejected — no COW)

Once `refcount[b] >= 2`, `b` is shared and READ-ONLY. `append` computes the
target physical block for each new token; if that block has `refcount > 1`, it
raises `PagedKVCacheError("cannot write to shared KV block; copy-on-write is not
implemented (Phase 4B)")`. No silent copy, no detach, no COW.

In correct use this guard is never hit: shared blocks are complete, and `append`
writes to the next free slot which lies in a NEW private block (allocated by
`ensure_capacity`). The guard is the safety net for any attempt to write into a
shared block.

## 9. Append after shared prefix

`A` prefix `[1,2,3,4]` (complete block 0). `B` shares block 0
(`B.context_length = 4`). `B` appends token 5 → `ensure_capacity` allocates a NEW
private block 1 for B (refcount 1); the write targets block 1 slot 0. Shared
block 0 is untouched. Verified by test. If, hypothetically, the shared block were
partial, the guard (§8) would reject the write rather than corrupt A — reported,
not worked around.

## 10–11. Release & reuse

`free(A)` decrements each of A's blocks; shared block X goes 2→1 (stays), private
blocks 1→0 (reclaimed). `free(B)` takes X 1→0 (reclaimed). No duplicate free
entries, no premature reclamation, no stale metadata, no negative refcount. After
both free, X is free and a future `allocate` gives it refcount 1 with no stale
sharing metadata (owner/refcount dropped at 0).

## 12. Cross-sequence isolation

Only matching complete prefix blocks are shared. Divergent blocks remain private
with independent refcount 1. Verified with `A=[1..8]`, `B=[1,2,3,4,9,10,11,12]`:
block0 shared (rc2), A block1 (Y) and B block1 (Z) private, `Y != Z`.

## 13. Physical tensor identity (mandatory)

Sharing means the SAME physical block id in both tables, hence the SAME storage.
`physical_for_logical(A, i) == physical_for_logical(B, i)` and
`physical_block_view(layer, that_id)` is literally the same tensor view
(same `data_ptr`). Tests assert block-id equality AND storage identity, never
"two tensors with equal values".

## 15. Reference-count invariants (extended)

- free: `refcount == 0` (absent).
- private: `refcount == 1`.
- shared: `refcount >= 2`.
- `refcount_of(b)` == number of sequence block-table references to `b` (the
  Phase 4A "exactly 1" assumption is generalized to "equals actual references",
  not weakened).

## 16–17. Conservation & capacity

Sharing does NOT change the number of allocated physical blocks — it only raises
refcounts. `allocated_blocks == len(_block_owner)` counts distinct physical
blocks; a shared block counts once. `free + allocated == total` holds.
`free_blocks()` (KVCapacityView) is unchanged and correctly reflects that a
shared block consumes ONE physical block. No `KVCapacityView` change needed.

## 18–19. Scheduler / KVCacheManager

No scheduler changes; scheduler stays unaware of prefixes/hashes/refcounts. No
`KVCacheManager._refcount`/`_physical_blocks`; it remains a thin adapter.

## 21. Concurrency

Share (retain + attach) is performed under the existing `_lock`, atomic w.r.t.
`free`/`_release_block`. No new locking. The negative-refcount / premature-reclaim
/ duplicate-free / reference-to-freed races are impossible because retain+attach
and release+reclaim each occur wholly under `_lock`.

## Why COW / eviction are NOT implemented
COW (4D) is the write-time backstop for shared blocks; Phase 4B instead *rejects*
shared-block writes. Eviction (4E) frees zero-active cache-resident blocks; no
persistent cache exists yet. Building either now violates the step boundary.

## Migration path to 4C/4D
4C adds a persistent prefix index (deterministic block-hash chain, the helper
here is a seed) so sharing is discovered automatically at admission/prefill.
4D adds COW: when a write targets a shared block, copy it to a private block and
proceed, replacing the Phase 4B rejection. Both build on `_refcount`,
`_share_block`, and `share_prefix_blocks` established here.
