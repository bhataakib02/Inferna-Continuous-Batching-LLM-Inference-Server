# Phase 4C — Persistent Prefix Index & Automatic Prefix Discovery: Design

**Status:** design + implementation contract for Phase 4C. Scope: an in-process
prefix index (metadata) enabling automatic discovery + reuse of complete
immutable prefix blocks, built on the Phase 4B sharing primitives. NO COW, NO
eviction, NO LRU/TTL/size policy, NO disk/cross-process/external persistence, NO
scheduler redesign.

`PagedKVCache` remains the SOLE physical allocator and KV owner; `_refcount`
stays authoritative. The prefix index is metadata only:

```
PrefixIndex (metadata)  ──lookup──▶  PagedKVCache  ──▶  physical KV blocks
```

---

## 1. Audit (built on Phase 4B primitives — not duplicated)

Reused as-is:
- `block_hash(token_ids, parent_hash="")` — deterministic blake2b chained hash.
- `matching_complete_prefix_blocks(a, b)` — pure token comparison.
- `_share_block(block_id, target, logical_index)` / `share_prefix_blocks(src, tgt, n)`
  — the authoritative retain+attach sharing mechanism (no tensor copy).
- `_full_blocks_of(seq)` — complete-block count.
- `_release_block(b)` — decrement/reclaim at 0.
- `_refcount`, `_block_tables`, `_block_owner`, `_free_blocks`, `free`, `reset`.

The index does NOT duplicate ownership, allocation, or refcount logic. It maps
prefix keys to physical block ids and defers all sharing to `share_prefix_blocks`.

## 2. Index ownership
The index is not the source of truth. `PagedKVCache` owns allocation/physical
blocks/tensors/refcounts/free list/block tables. The index answers only: "which
physical block corresponds to this deterministic prefix key?"

## 3. Prefix key (deterministic hash chain)
Per complete block `i` (tokens `blk_i`):
```
h_0 = block_hash(blk_0)
h_i = block_hash(blk_i, parent_hash=h_{i-1})   # chained
```
Reuses the Phase 4B `block_hash` (blake2b, deterministic across processes). No
`hash()`. The chain makes each key encode the entire prefix up to and including
that block, so identical block contents at different positions do not collide
semantically.

## 4. Full blocks only
Only complete blocks (`floor(len(tokens)/block_size)`) are hashed/registered/
looked up. A partial final block is never indexed.

## 5. Index entry
```
@dataclass(frozen=True)
class _PrefixEntry:
    block_hash: str          # chained key
    physical_block_id: int
    block_index: int         # position in the prefix (logical block index)
    parent_hash: str         # chain link (\"\" for block 0)
    token_ids: tuple[int]    # the block_size token ids (collision validation)
```
Structures inside `PagedKVCache`:
- `_prefix_index: dict[str, _PrefixEntry]` — key → entry.
- `_block_to_prefix_keys: dict[int, set[str]]` — reverse map for O(1)-ish
  cleanup when a block is reclaimed.
No K/V tensors are stored in the index; no physical duplication.

## 6. Index consistency invariant
For every index entry: the physical block exists, is allocated, has refcount
>= 1, corresponds to the exact indexed prefix (validated by `token_ids`), and is
immutable while indexed (it is a complete block; writes into shared blocks are
rejected by Phase 4B's guard). An entry NEVER points to a free/reclaimed/invalid
block.

## 7–8. Registration (timing)
`register_prefix(sequence_id, token_ids)` registers each COMPLETE block of the
sequence, in order, chaining hashes. It is called ONLY after the block's KV is
fully written (i.e. `_full_blocks_of(seq)` complete blocks). Order enforced:
allocate → append (write) → register. Never register before the KV is written
(that would expose uninitialized data). Registration is idempotent: re-registering
the same key to the same physical block is a no-op; a key already mapped to a
DIFFERENT live block keeps the existing entry (first-writer-wins; the other
sequence simply owns its own private identical block — no corruption).

## 9–10. Lookup (longest complete prefix)
`lookup_prefix(token_ids) -> list[int]`: walk complete blocks in order; for each,
compute the chained hash, look it up; if found AND `entry.token_ids` equals the
block's tokens (collision validation) AND the physical block is still allocated
(`refcount >= 1`), record it and continue; otherwise STOP. Returns the physical
block ids of the longest matching complete-block prefix (possibly empty). O(matched
blocks) dict lookups + token compares — never scans sequences or the whole index.

## 11. Automatic sharing
`discover_and_share_prefix(target_seq, token_ids) -> list[int]`:
`blocks = lookup_prefix(token_ids)`; if non-empty, call
`share_prefix_blocks(source=<owner of those blocks>, target, n=len(blocks))` —
but since the blocks are already identified by id, we retain+attach them directly
via the existing `_share_block` primitive (no source-sequence needed). Returns the
shared physical block ids. Uses the Phase 4B retain/attach path; no duplication.

## 12. No physical KV copy
Reuse yields the SAME physical block id (and storage `data_ptr`) in the target's
table, refcount incremented. Tests assert block-id + storage identity + refcount,
never equal values.

## 13. Index ↔ refcount interaction (explicit decision)
**The index does NOT create an independent physical reference.** An index entry
points to a block kept alive by ACTIVE sequence ownership. If all sequence owners
disappear, the block reaches refcount 0 and is reclaimed — and the index entry is
removed as part of reclamation (§14). Persistent cache residency with an
independent cache reference (refcount contribution) is deferred to Phase 4E
(eviction). This is the simplest safe model and is documented here as the chosen
Phase 4C behavior.

## 14. Reclaim cleanup
When `_release_block` drops a block to 0, before returning it to the free list it
removes every index key in `_block_to_prefix_keys[block]` from `_prefix_index`,
then clears the reverse entry. After reclamation, `lookup_prefix` can never return
that block. No dangling `index → freed block`.

## 15. Shared-block release + index
`free(A)` on a shared block leaves it at refcount 1 (B still owns it) — the index
entry stays valid. `free(B)` drops it to 0 → reclaimed → index entry removed
(§14). Tested explicitly.

## 16. Collision safety
Keys are blake2b chained hashes (deterministic). Additionally, each entry stores
the block's `token_ids`; lookup validates exact token equality before reuse, so a
(astronomically unlikely) hash collision cannot cause wrong-KV reuse — it simply
falls through to a miss. No full-token copy store beyond the per-block token ids
already needed for validation.

## 17–20. Multiple sequences / suffix / no-match / empty
- Multiple sequences reusing the same prefix raise the shared block's refcount
  accordingly (3-way → block refcount reflects all live owners).
- After reuse, the target continues with NEW private suffix blocks (refcount 1);
  shared prefix untouched.
- No match → `lookup_prefix` returns `[]`; normal allocation proceeds; no refcount
  change to unrelated blocks; no index corruption.
- Empty token sequence → no complete blocks → no entries, empty lookup.

## 21. Reset
`reset()` clears `_prefix_index` and `_block_to_prefix_keys` alongside the other
maps. After reset: index empty, refcount map empty, ownership map empty, all free.

## 22. Failure cleanup
A failed sequence is freed via the same `free` path → its blocks decrement →
those reaching 0 are reclaimed and their index entries removed. No stale lookup.

## 24. Concurrency
All index mutation (register/lookup/cleanup) occurs under the existing `_lock`
(`RLock`). Reclamation removes index entries in the SAME `_lock`-held critical
section as the refcount-0 transition, so a lookup cannot observe a key whose block
was concurrently freed and then attach a freed block: lookup validates
`refcount >= 1` under the lock, and reclamation removes the key under the lock, so
either lookup sees the entry (block still alive) or it's already gone. No new
locking. Discovery+share is a single locked op path via `share_prefix_blocks`.

## 25. Capacity
Lookup/sharing consumes ZERO new physical blocks; `free_blocks()` unchanged by
reuse. Only refcounts change. `KVCapacityView` unchanged.

## 26–27. Scheduler / KVCacheManager boundaries
No scheduler changes; scheduler stays unaware of hashes/keys/block ids/tensors/
index. No `KVCacheManager._refcount`/`_physical_blocks`/`_k_blocks`/`_v_blocks`;
the index lives in `PagedKVCache`, not a second allocator.

## 30. Lookup complexity
O(matched complete blocks): one dict lookup + one token-tuple compare per matched
block. No sequence scan, no whole-index scan, no tensor copy.

## Why COW / eviction are NOT implemented
COW (4D) replaces the shared-block write rejection with copy-to-private; eviction
(4E) adds an independent cache reference + LRU reclaim of zero-active cache blocks.
Neither is built here; the index deliberately holds no independent reference so it
never keeps a block artificially alive (that residency is a 4E concern).

## Migration path to 4D/4E
4D: on a write targeting a shared block, copy it to a private block (replacing the
Phase 4B rejection); the index entry keeps pointing at the original shared block.
4E: give the index an independent cache reference (+1 refcount) so a block can
outlive its sequences as cache-resident, and add LRU reclaim of zero-active
cache-resident blocks (removing their index entries on eviction).
