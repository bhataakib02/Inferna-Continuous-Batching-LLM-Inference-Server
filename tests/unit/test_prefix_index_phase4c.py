"""Phase 4C — persistent prefix index & automatic prefix discovery tests.

Scope: an in-process prefix index (metadata) that discovers and reuses COMPLETE
immutable prefix blocks via the Phase 4B sharing primitives. NO COW, NO eviction.

Sharing evidence is always the REAL physical state: SAME physical block id +
SAME tensor storage (data_ptr) + refcount — never "equal values".
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.kv_cache.paged_cache import PagedKVCache, PagedKVCacheError


def make_cache(num_blocks=16, block_size=4, num_layers=2, num_heads=2, head_dim=3):
    return PagedKVCache(
        num_layers=num_layers, num_blocks=num_blocks, block_size=block_size,
        num_heads=num_heads, head_dim=head_dim, dtype=torch.float32, device="cpu",
    )


def kv(cache, n, fill):
    out = []
    for layer in range(cache.num_layers):
        base = float(fill) + layer * 0.01
        out.append((torch.full((n, cache.num_heads, cache.head_dim), base),
                    torch.full((n, cache.num_heads, cache.head_dim), base + 100.0)))
    return out


def write(cache, sid, n_tokens, fill):
    cache.allocate(sid, 0)
    cache.append(sid, kv(cache, n_tokens, fill))


def same_storage(cache, layer, a, b, which="k"):
    return (cache.physical_block_view(layer, a, which).data_ptr()
            == cache.physical_block_view(layer, b, which).data_ptr())


def assert_prefix_index_invariants(cache: PagedKVCache) -> None:
    """Phase 4C invariant check, UPDATED for the Phase 4E cache-residency change.

    In Phase 4E a registered prefix block holds ONE independent cache reference,
    so the authoritative refcount is now:
        refcount(b) == active_sequence_references(b) + cache_residency_reference(b)
    (Phase 4C asserted refcount == active references only.) We delegate to the
    cache's own Phase 4E invariant checker, which enforces this formula plus index
    validity and no dangling entries. No index entry may point to a free block.
    """
    cache.assert_prefix_cache_invariants()
    free = set(cache._free_blocks)
    for _key, block_id in cache.prefix_index_map().items():
        assert block_id not in free


# ── A/B/C. deterministic block hash / key equality ────────────────────────────

def test_A_deterministic_block_hash():
    c = make_cache()
    assert c.block_hash([1, 2, 3, 4]) == c.block_hash([1, 2, 3, 4])


def test_B_identical_prefixes_same_key():
    c = make_cache()
    k1 = c.block_hash([1, 2, 3, 4])
    k2 = c.block_hash([5, 6, 7, 8], parent_hash=k1)
    k1b = c.block_hash([1, 2, 3, 4])
    k2b = c.block_hash([5, 6, 7, 8], parent_hash=k1b)
    assert k1 == k1b and k2 == k2b


def test_C_different_prefixes_different_keys():
    c = make_cache()
    assert c.block_hash([1, 2, 3, 4]) != c.block_hash([1, 2, 3, 5])
    k1 = c.block_hash([1, 2, 3, 4])
    assert c.block_hash([5, 6, 7, 8], parent_hash=k1) != c.block_hash([5, 6, 7, 8])


# ── D/E/F. registration ───────────────────────────────────────────────────────

def test_D_first_complete_block_registration():
    c = make_cache()
    write(c, "A", 4, 1.0)
    assert c.register_prefix("A", [1, 2, 3, 4]) == 1
    assert c.prefix_index_size() == 1
    assert_prefix_index_invariants(c)


def test_E_multiple_complete_block_registration():
    c = make_cache()
    write(c, "A", 8, 1.0)
    assert c.register_prefix("A", [1, 2, 3, 4, 5, 6, 7, 8]) == 2
    assert c.prefix_index_size() == 2
    assert_prefix_index_invariants(c)


def test_F_partial_block_not_registered():
    c = make_cache()
    write(c, "A", 6, 1.0)  # 1 complete + partial
    assert c.register_prefix("A", [1, 2, 3, 4, 5, 6]) == 1
    assert c.prefix_index_size() == 1  # partial not indexed
    assert_prefix_index_invariants(c)


# ── G/H/I. lookup ─────────────────────────────────────────────────────────────

def test_G_lookup_exact_matching_prefix():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    assert c.lookup_prefix([1, 2, 3, 4]) == c.blocks_for_sequence("A")


def test_H_lookup_returns_longest_matching_prefix():
    c = make_cache()
    write(c, "A", 12, 1.0)
    c.register_prefix("A", list(range(1, 13)))
    # target matches first 2 blocks then diverges
    target = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99, 100]
    assert c.lookup_prefix(target) == c.blocks_for_sequence("A")[:2]


def test_I_no_match_returns_empty():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    assert c.lookup_prefix([9, 10, 11, 12]) == []


# ── J/K/L/M. automatic sharing ────────────────────────────────────────────────

def test_J_auto_sharing_increments_refcount():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    c.discover_and_share_prefix("B", [1, 2, 3, 4])
    # Phase 4E: refcount = A(1) + B(1) + cache residency(1) = 3.
    assert c.refcount_of(x) == 3
    assert_prefix_index_invariants(c)


def test_K_auto_sharing_same_physical_block_id():
    c = make_cache()
    write(c, "A", 8, 1.0)
    c.register_prefix("A", list(range(1, 9)))
    shared = c.discover_and_share_prefix("B", list(range(1, 9)) + [99, 100])
    assert shared == c.blocks_for_sequence("A")[:2]
    for i in range(2):
        assert c.physical_for_logical("A", i) == c.physical_for_logical("B", i)


def test_L_auto_sharing_same_tensor_storage():
    c = make_cache()
    write(c, "A", 8, 5.0)
    c.register_prefix("A", list(range(1, 9)))
    c.discover_and_share_prefix("B", list(range(1, 9)))
    for i in range(2):
        pa, pb = c.physical_for_logical("A", i), c.physical_for_logical("B", i)
        for layer in range(c.num_layers):
            assert same_storage(c, layer, pa, pb, "k")
            assert same_storage(c, layer, pa, pb, "v")
    # data identical through both
    ga, gb = c.gather("A"), c.gather("B")
    for layer in range(c.num_layers):
        assert torch.equal(ga[layer][0][:, :8, :], gb[layer][0])


def test_M_sharing_no_increase_physical_allocation():
    c = make_cache()
    write(c, "A", 8, 1.0)
    c.register_prefix("A", list(range(1, 9)))
    alloc_before = len(c.ownership_map())
    free_before = c.num_free_blocks()
    c.discover_and_share_prefix("B", list(range(1, 9)))
    assert len(c.ownership_map()) == alloc_before
    assert c.num_free_blocks() == free_before
    assert_prefix_index_invariants(c)


# ── N. suffix gets a private block ────────────────────────────────────────────

def test_N_suffix_private_block():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    c.discover_and_share_prefix("B", [1, 2, 3, 4])
    shared = c.blocks_for_sequence("B")[0]
    c.append("B", kv(c, 1, 9.0))  # token 5 -> new private block
    newb = c.blocks_for_sequence("B")[1]
    assert newb != shared and c.refcount_of(newb) == 1
    # Phase 4E: shared block = A(1) + B(1) + cache(1) = 3, untouched by suffix.
    assert c.refcount_of(shared) == 3
    assert torch.all(c.gather("A")[0][0] == 1.0)
    assert_prefix_index_invariants(c)


# ── O. index cleanup when block reaches refcount 0 ────────────────────────────

def test_O_index_cleanup_on_reclaim():
    """UPDATED for Phase 4E: a registered block holds a cache reference, so
    freeing the creating sequence leaves it CACHE-RESIDENT (refcount 1 = cache
    ref), NOT reclaimed. Explicit eviction (or reset) then reclaims it and purges
    the index. (Phase 4C reclaimed it immediately on free; that is the intended
    4C->4E residency change.)"""
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    assert c.prefix_index_size() == 1
    c.free("A")
    # 4E: stays resident via the cache reference.
    assert c.refcount_of(x) == 1 and c.is_cache_resident(x)
    assert x not in c._free_blocks
    assert c.prefix_index_size() == 1
    assert c.lookup_prefix([1, 2, 3, 4]) == [x]   # still a hit while resident
    # Eviction reclaims it and purges the index.
    assert c.evict_lru() == x
    assert c.refcount_of(x) == 0 and x in c._free_blocks
    assert c.prefix_index_size() == 0
    assert c.lookup_prefix([1, 2, 3, 4]) == []
    assert_prefix_index_invariants(c)


# ── P. index valid when one of multiple owners disappears ─────────────────────

def test_P_index_valid_while_any_owner_alive():
    """UPDATED for Phase 4E: after both active sequences free, the block remains
    cache-resident (refcount 1 = cache ref) until eviction, rather than being
    reclaimed at the last sequence."""
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    c.discover_and_share_prefix("B", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(x) == 3                  # A + B + cache
    c.free("A")
    assert c.refcount_of(x) == 2                  # B + cache
    assert c.prefix_index_size() == 1
    assert c.lookup_prefix([1, 2, 3, 4]) == [x]
    c.free("B")
    assert c.refcount_of(x) == 1                  # cache ref remains (resident)
    assert c.is_cache_resident(x) and c.prefix_index_size() == 1
    c.evict_lru()                                 # now reclaimed
    assert c.refcount_of(x) == 0
    assert c.prefix_index_size() == 0
    assert_prefix_index_invariants(c)


# ── Q. three-way sharing with correct refcounts ───────────────────────────────

def test_Q_three_way_sharing_refcounts():
    c = make_cache()
    # A and B: [1..8]; C: [1,2,3,4,5,6,9,10]
    write(c, "A", 8, 1.0)
    c.register_prefix("A", [1, 2, 3, 4, 5, 6, 7, 8])
    c.discover_and_share_prefix("B", [1, 2, 3, 4, 5, 6, 7, 8])
    c.discover_and_share_prefix("C", [1, 2, 3, 4, 9, 10, 11, 12])
    x = c.blocks_for_sequence("A")[0]
    y = c.blocks_for_sequence("A")[1]
    # Phase 4E: both blocks are cache-resident (+1). x = A+B+C+cache = 4;
    # y = A+B+cache = 3 (C diverged in block 1).
    assert c.refcount_of(x) == 4
    assert c.refcount_of(y) == 3
    assert len(c.blocks_for_sequence("C")) == 1  # only first block reused
    assert_prefix_index_invariants(c)


# ── R. different suffixes: only common complete block shared ──────────────────

def test_R_different_suffix_only_common_block():
    c = make_cache()
    write(c, "A", 8, 1.0)
    c.register_prefix("A", [1, 2, 3, 4, 5, 6, 7, 8])
    shared = c.discover_and_share_prefix("B", [1, 2, 3, 4, 9, 10, 11, 12])
    assert len(shared) == 1
    assert c.refcount_of(shared[0]) == 3   # A + B + cache (Phase 4E)
    c.append("B", kv(c, 4, 2.0))  # B's divergent block, private
    assert c.physical_for_logical("A", 1) != c.physical_for_logical("B", 1)
    assert_prefix_index_invariants(c)


# ── S. partial final block never reused ───────────────────────────────────────

def test_S_partial_final_block_not_reused():
    c = make_cache()
    write(c, "A", 6, 1.0)  # 1 complete + partial
    c.register_prefix("A", [1, 2, 3, 4, 5, 6])
    # target shares complete block, partial not reusable
    shared = c.discover_and_share_prefix("B", [1, 2, 3, 4, 5, 9])
    assert len(shared) == 1
    assert_prefix_index_invariants(c)


# ── T. reset clears index ─────────────────────────────────────────────────────

def test_T_reset_clears_index():
    c = make_cache()
    write(c, "A", 8, 1.0)
    c.register_prefix("A", list(range(1, 9)))
    c.reset()
    assert c.prefix_index_size() == 0
    assert c.refcount_map() == {}
    assert c.ownership_map() == {}
    assert c.num_free_blocks() == c.num_blocks
    assert c.lookup_prefix([1, 2, 3, 4]) == []
    assert_prefix_index_invariants(c)


# ── U. failure cleanup ────────────────────────────────────────────────────────

def test_U_failure_cleanup():
    """UPDATED for Phase 4E: a failed sequence's registered block stays
    cache-resident after free; the cache reference (not the sequence) keeps it
    alive until eviction/reset."""
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    # A "fails" -> freed via the same path; block remains cache-resident.
    c.free("A")
    assert c.is_cache_resident(x) and c.refcount_of(x) == 1
    assert c.prefix_index_size() == 1
    # eviction (or reset) reclaims it.
    c.evict_lru()
    assert c.prefix_index_size() == 0
    assert c.lookup_prefix([1, 2, 3, 4]) == []
    assert_prefix_index_invariants(c)


# ── V. no dangling block ids after churn ──────────────────────────────────────

def test_V_no_dangling_after_churn():
    """UPDATED for Phase 4E: registered blocks stay cache-resident after free.
    No index entry may point at a FREE block at any point. At the end, evicting
    all cache-resident blocks reclaims everything (no dangling entries)."""
    c = make_cache(num_blocks=8, block_size=4)
    for i in range(6):
        sid = f"s{i}"
        write(c, sid, 4, float(i + 1))
        c.register_prefix(sid, [i, i + 1, i + 2, i + 3])
        c.free(sid)   # block stays cache-resident (cache ref)
        # no index entry may ever point at a free block
        for _k, b in c.prefix_index_map().items():
            assert b not in set(c._free_blocks)
        assert_prefix_index_invariants(c)
    # Evict everything; note capacity-triggered eviction may already have evicted
    # some during allocation once the pool filled with cache-resident blocks.
    while c.evict_lru() is not None:
        pass
    assert c.prefix_index_size() == 0
    assert c.num_free_blocks() == c.num_blocks
    assert_prefix_index_invariants(c)


# ── W. failed discovery/share leaves state unchanged ──────────────────────────

def test_W_failed_share_into_occupied_target_rolls_back():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    write(c, "B", 4, 2.0)  # B already allocated
    x = c.blocks_for_sequence("A")[0]
    rc_before = c.refcount_of(x)
    with pytest.raises(PagedKVCacheError, match="already has an allocation"):
        c.discover_and_share_prefix("B", [1, 2, 3, 4])
    # Phase 4E: A(1) + cache(1) = 2, unchanged by the failed share.
    assert c.refcount_of(x) == rc_before == 2
    assert_prefix_index_invariants(c)


# ── X. lifecycle safety (the §23 ordered sequence) ────────────────────────────

def test_X_full_lifecycle_ordering():
    c = make_cache()
    write(c, "A", 8, 1.0)              # 1. A creates prefix
    c.register_prefix("A", list(range(1, 9)))  # 2. A registers
    assert_prefix_index_invariants(c)
    shared = c.discover_and_share_prefix("B", list(range(1, 9)))  # 3-5. B looks up + shares
    assert len(shared) == 2
    c.append("B", kv(c, 4, 9.0))       # 6. B private suffix
    assert_prefix_index_invariants(c)
    c.free("A")                        # 7. A terminates
    # Phase 4E: shared blocks now B(1) + cache(1) = 2 (B still works).
    assert all(c.refcount_of(b) == 2 for b in shared)  # 8. B still works
    assert c.gather("B") is not None
    assert_prefix_index_invariants(c)
    c.free("B")                        # 9. B terminates -> blocks stay resident
    assert all(c.is_cache_resident(b) for b in shared)
    # 10-11. evict to reclaim; index removed
    while c.evict_lru() is not None:
        pass
    assert c.prefix_index_size() == 0
    assert c.num_free_blocks() == c.num_blocks
    assert_prefix_index_invariants(c)


# ── Y. registration only after complete KV write ──────────────────────────────

def test_Y_registration_only_after_complete_write():
    c = make_cache()
    c.allocate("A", 0)
    # No KV written yet -> no complete blocks -> nothing registered.
    assert c.register_prefix("A", [1, 2, 3, 4]) == 0
    assert c.prefix_index_size() == 0
    # Write the block, then register.
    c.append("A", kv(c, 4, 1.0))
    assert c.register_prefix("A", [1, 2, 3, 4]) == 1
    assert c.prefix_index_size() == 1
    assert_prefix_index_invariants(c)


# ── Z. refcount == actual sequence references (with index) ────────────────────

def test_Z_refcount_equals_references_with_index():
    c = make_cache()
    write(c, "A", 8, 1.0)
    c.register_prefix("A", list(range(1, 9)))
    c.discover_and_share_prefix("B", list(range(1, 9)))
    c.discover_and_share_prefix("C", [1, 2, 3, 4, 9, 10, 11, 12])
    assert_prefix_index_invariants(c)  # includes refcount == references check


# ── collision validation: a hash hit with different tokens is not reused ──────

def test_collision_validation_rejects_mismatched_tokens():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    key = c.block_hash([1, 2, 3, 4])
    # Tamper the stored entry's token_ids to simulate a hash collision with
    # different real tokens; lookup must then MISS (validation fails).
    import dataclasses
    entry = c._prefix_index[key]
    c._prefix_index[key] = dataclasses.replace(entry, token_ids=(9, 9, 9, 9))
    assert c.lookup_prefix([1, 2, 3, 4]) == []  # token validation rejects reuse


# ── empty prefix ──────────────────────────────────────────────────────────────

def test_empty_prefix_handled():
    c = make_cache()
    c.allocate("A", 0)
    assert c.register_prefix("A", []) == 0
    assert c.lookup_prefix([]) == []
    assert c.discover_and_share_prefix("B", []) == []
    assert not c.has_sequence("B")
    assert_prefix_index_invariants(c)
