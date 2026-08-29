"""Phase 4E — prefix cache residency & LRU eviction tests.

Scope: the prefix index now holds ONE independent cache residency reference per
resident physical block, so cached prefix blocks outlive their creating
sequences; true LRU eviction reclaims inactive cache-resident blocks. NO
TTL/LFU/ARC/2Q, NO external cache.

Physical refcount formula (authoritative, single count):
    refcount(b) = active_sequence_references(b) + cache_residency_reference(b)
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.kv_cache.paged_cache import PagedKVCache, PagedKVCacheError


def make_cache(num_blocks=16, block_size=4, num_layers=1, num_heads=1, head_dim=2):
    return PagedKVCache(
        num_layers=num_layers, num_blocks=num_blocks, block_size=block_size,
        num_heads=num_heads, head_dim=head_dim, dtype=torch.float32, device="cpu",
    )


def kv(cache, n, fill):
    return [(torch.full((n, cache.num_heads, cache.head_dim), float(fill)),
             torch.full((n, cache.num_heads, cache.head_dim), float(fill) + 100.0))
            for _ in range(cache.num_layers)]


def write(cache, sid, n_tokens, fill):
    cache.allocate(sid, 0)
    cache.append(sid, kv(cache, n_tokens, fill))


def assert_prefix_cache_invariants(cache: PagedKVCache) -> None:
    cache.assert_prefix_cache_invariants()


# ── A/B/C. registration cache reference + idempotency ─────────────────────────

def test_A_registration_acquires_cache_reference():
    c = make_cache()
    write(c, "A", 4, 1.0)
    x = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(x) == 1
    c.register_prefix("A", [1, 2, 3, 4])
    assert c.refcount_of(x) == 2 and c.is_cache_resident(x)  # A + cache
    assert_prefix_cache_invariants(c)


def test_B_registration_idempotent():
    c = make_cache()
    write(c, "A", 4, 1.0)
    x = c.blocks_for_sequence("A")[0]
    c.register_prefix("A", [1, 2, 3, 4])
    c.register_prefix("A", [1, 2, 3, 4])
    c.register_prefix("A", [1, 2, 3, 4])
    assert c.refcount_of(x) == 2  # still A + ONE cache ref
    assert_prefix_cache_invariants(c)


def test_C_duplicate_registration_no_double_cache_ref():
    c = make_cache()
    write(c, "A", 8, 1.0)
    c.register_prefix("A", list(range(1, 9)))
    x, y = c.blocks_for_sequence("A")[0], c.blocks_for_sequence("A")[1]
    assert c.refcount_of(x) == 2 and c.refcount_of(y) == 2
    c.register_prefix("A", list(range(1, 9)))
    assert c.refcount_of(x) == 2 and c.refcount_of(y) == 2
    assert_prefix_cache_invariants(c)


# ── D/E. active+cache counting; sequence release leaves resident ──────────────

def test_D_active_plus_cache_counted():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    c.discover_and_share_prefix("B", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(x) == 3          # A + B + cache
    assert c._active_seq_refs(x) == 2
    assert_prefix_cache_invariants(c)


def test_E_sequence_release_leaves_cache_resident():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    c.free("A")
    assert c.refcount_of(x) == 1 and c.is_cache_resident(x)  # cache ref remains
    assert x not in c._free_blocks
    assert c.reclaimable_blocks() == 1
    assert_prefix_cache_invariants(c)


# ── F/G. eviction reclaims inactive; active protected ─────────────────────────

def test_F_eviction_reclaims_inactive_block():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    c.free("A")
    assert c.evict_lru() == x
    assert c.refcount_of(x) == 0 and x in c._free_blocks
    assert c.prefix_index_size() == 0 and not c.is_cache_resident(x)
    assert_prefix_cache_invariants(c)


def test_G_active_block_not_evicted():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(x) == 2               # A active + cache
    assert c.evict_lru() is None               # A active -> not evictable
    assert c.is_cache_resident(x) and c.refcount_of(x) == 2
    c.free("A")
    assert c.evict_lru() == x                  # now evictable
    assert_prefix_cache_invariants(c)


# ── H/I/J. LRU ordering, MRU promotion, true LRU eviction ─────────────────────

def _seed_three(c):
    ids = {}
    for sid, toks, fill in [("A", [1, 2, 3, 4], 1.0),
                            ("B", [5, 6, 7, 8], 2.0),
                            ("C", [9, 10, 11, 12], 3.0)]:
        write(c, sid, 4, fill)
        c.register_prefix(sid, toks)
        c.free(sid)
        ids[sid] = c.prefix_index_map()[c.block_hash(toks)]
    return ids


def test_H_lru_ordering():
    c = make_cache()
    ids = _seed_three(c)
    assert c.lru_order() == [ids["A"], ids["B"], ids["C"]]  # insertion order


def test_I_cache_hit_promotes_mru():
    c = make_cache()
    ids = _seed_three(c)
    c.lookup_prefix([1, 2, 3, 4])   # hit A -> MRU
    assert c.lru_order() == [ids["B"], ids["C"], ids["A"]]
    c.lookup_prefix([5, 6, 7, 8])   # hit B -> MRU
    assert c.lru_order() == [ids["C"], ids["A"], ids["B"]]


def test_J_eviction_follows_true_lru():
    c = make_cache()
    ids = _seed_three(c)
    c.lookup_prefix([1, 2, 3, 4])   # A -> MRU; order B,C,A
    assert c.evict_lru() == ids["B"]   # LRU is B
    assert c.evict_lru() == ids["C"]
    assert c.evict_lru() == ids["A"]
    assert c.evict_lru() is None
    assert_prefix_cache_invariants(c)


# ── K. eviction under capacity pressure (via allocate) ────────────────────────

def test_K_capacity_triggered_eviction():
    c = make_cache(num_blocks=3)
    ids = _seed_three(c)   # 3 cache-resident inactive blocks, pool full
    assert c.num_free_blocks() == 0 and c.reclaimable_blocks() == 3
    c.allocate("D", 2)     # must evict 2 LRU (A, B) to satisfy
    assert len(c.blocks_for_sequence("D")) == 2
    # A and B evicted; C remains resident
    assert not c.is_cache_resident(ids["A"]) and not c.is_cache_resident(ids["B"])
    assert c.is_cache_resident(ids["C"])
    assert_prefix_cache_invariants(c)


# ── L. insufficient reclaimable capacity fails cleanly ────────────────────────

def test_L_insufficient_capacity_fails_clean():
    c = make_cache(num_blocks=2)
    write(c, "A", 8, 1.0)   # A active, uses both blocks, no cache ref
    assert c.num_free_blocks() == 0 and c.reclaimable_blocks() == 0
    with pytest.raises(PagedKVCacheError, match="Cannot allocate"):
        c.allocate("B", 1)
    assert_prefix_cache_invariants(c)


# ── M/N. cache hit adds active ref only; miss unchanged ───────────────────────

def test_M_cache_hit_adds_active_ref_only():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    c.free("A")                     # only cache ref (1)
    assert c.refcount_of(x) == 1
    c.discover_and_share_prefix("B", [1, 2, 3, 4])  # B hits -> +active
    assert c.refcount_of(x) == 2    # B active + cache
    assert c.is_cache_resident(x)   # cache ref remains
    assert_prefix_cache_invariants(c)


def test_N_cache_miss_leaves_cache_unchanged():
    c = make_cache()
    ids = _seed_three(c)
    order_before = c.lru_order()
    stats_before = c.cache_stats()
    assert c.discover_and_share_prefix("Z", [99, 98, 97, 96]) == []
    assert c.lru_order() == order_before
    assert c.cache_stats()["misses"] == stats_before["misses"] + 1
    assert not c.has_sequence("Z")
    assert_prefix_cache_invariants(c)


# ── O/P. COW interaction ──────────────────────────────────────────────────────

def test_O_cow_keeps_cache_ref_on_original():
    c = make_cache()
    write(c, "A", 4, 10.0)
    c.register_prefix("A", [1, 2, 3, 4])
    c.discover_and_share_prefix("B", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(x) == 3   # A + B + cache
    c._seq_lengths["A"] = 0
    c.append("A", kv(c, 1, 99.0))  # A COWs -> Y
    y = c.blocks_for_sequence("A")[0]
    assert y != x
    assert c.refcount_of(x) == 2   # B + cache (A left)
    assert c.is_cache_resident(x) and not c.is_cache_resident(y)
    assert_prefix_cache_invariants(c)


def test_P_cow_block_not_replacing_prefix_entry():
    c = make_cache()
    write(c, "A", 4, 10.0)
    c.register_prefix("A", [1, 2, 3, 4])
    c.discover_and_share_prefix("B", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    c._seq_lengths["B"] = 0
    c.append("B", kv(c, 1, 77.0))  # B COWs -> Z
    z = c.blocks_for_sequence("B")[0]
    key = c.block_hash([1, 2, 3, 4])
    assert c.prefix_index_map()[key] == x   # index still on X
    assert z not in c.prefix_index_map().values()
    assert_prefix_cache_invariants(c)


# ── Q/R/S. aliasing (multiple keys -> one block) ──────────────────────────────

def _make_alias(c):
    """Create two prefix keys pointing at ONE physical block by manually adding a
    second key to the reverse map + index (both refer to the same resident block).
    This exercises the alias model without needing two token sequences that
    collide physically."""
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])   # key P1 -> X, cache ref acquired
    x = c.blocks_for_sequence("A")[0]
    import dataclasses
    from src.kv_cache.paged_cache import _PrefixEntry
    p2 = "ALIAS_KEY_FOR_X"
    c._prefix_index[p2] = _PrefixEntry(block_hash=p2, physical_block_id=x,
                                       block_index=0, parent_hash="",
                                       token_ids=(1, 2, 3, 4))
    c._block_to_prefix_keys[x].add(p2)
    return x, p2


def test_Q_multiple_keys_one_cache_ref():
    c = make_cache()
    x, p2 = _make_alias(c)
    # Still exactly ONE cache residency reference for X.
    c.free("A")
    assert c.refcount_of(x) == 1 and c.is_cache_resident(x)  # single cache ref
    assert len(c._block_to_prefix_keys[x]) == 2               # two keys, one block
    assert_prefix_cache_invariants(c)


def test_RS_alias_eviction_frees_block_with_all_keys():
    c = make_cache()
    x, p2 = _make_alias(c)
    c.free("A")
    # Eviction operates on the physical block: it removes ALL of X's keys and the
    # single cache ref together (no per-key partial eviction that dangles).
    assert c.evict_lru() == x
    assert x in c._free_blocks and c.refcount_of(x) == 0
    assert p2 not in c.prefix_index_map()   # both keys gone
    assert c.prefix_index_size() == 0
    assert_prefix_cache_invariants(c)


# ── T. reset clears cache ─────────────────────────────────────────────────────

def test_T_reset_clears_cache():
    c = make_cache()
    _seed_three(c)
    c.reset()
    assert c.num_free_blocks() == c.num_blocks
    assert c.prefix_index_size() == 0
    assert c.lru_order() == []
    assert c.reclaimable_blocks() == 0
    assert c.refcount_map() == {}
    assert c.ownership_map() == {}
    stats = c.cache_stats()
    assert stats["hits"] == 0 and stats["misses"] == 0 and stats["evictions"] == 0
    assert_prefix_cache_invariants(c)


# ── U. registration failure rollback (unknown sequence) ───────────────────────

def test_U_registration_failure_no_partial_state():
    c = make_cache()
    with pytest.raises(PagedKVCacheError, match="no allocation"):
        c.register_prefix("ghost", [1, 2, 3, 4])
    assert c.prefix_index_size() == 0
    assert c.reclaimable_blocks() == 0
    assert_prefix_cache_invariants(c)


# ── V. eviction of active LRU candidate is skipped (no half-evict) ────────────

def test_V_eviction_skips_active_lru_candidate():
    c = make_cache()
    # A resident+active (kept alive), B resident+inactive.
    write(c, "A", 4, 1.0); c.register_prefix("A", [1, 2, 3, 4])  # A active
    write(c, "B", 4, 2.0); c.register_prefix("B", [5, 6, 7, 8]); c.free("B")  # B inactive
    xa = c.blocks_for_sequence("A")[0]
    xb = c.prefix_index_map()[c.block_hash([5, 6, 7, 8])]
    # LRU order: A (front), B. A is active -> evict_lru skips A, evicts B.
    assert c.lru_order()[0] == xa
    assert c.evict_lru() == xb
    assert c.is_cache_resident(xa)   # A untouched (still active)
    assert_prefix_cache_invariants(c)


# ── W/X. no dangling index/LRU entries after full churn ───────────────────────

def test_WX_no_dangling_entries():
    c = make_cache(num_blocks=6)
    for i in range(4):
        sid = f"s{i}"
        write(c, sid, 4, float(i + 1))
        c.register_prefix(sid, [i, i + 1, i + 2, i + 3])
        c.free(sid)
    # evict everything; no dangling index or LRU entries at any step
    while c.evict_lru() is not None:
        assert_prefix_cache_invariants(c)
    assert c.prefix_index_size() == 0
    assert c.lru_order() == []
    assert c.num_free_blocks() == c.num_blocks


# ── Y. no duplicate cache ownership ───────────────────────────────────────────

def test_Y_no_duplicate_cache_ownership():
    c = make_cache()
    write(c, "A", 8, 1.0)
    c.register_prefix("A", list(range(1, 9)))
    # register again + share + re-register: cache ref count per block stays 1.
    c.register_prefix("A", list(range(1, 9)))
    c.discover_and_share_prefix("B", list(range(1, 9)))
    c.register_prefix("B", list(range(1, 9)))
    for b in c.blocks_for_sequence("A")[:2]:
        # refcount = A(1) + B(1) + cache(1) = 3, exactly one cache ref
        assert c.refcount_of(b) == 3
        assert b in c._cache_resident
    assert_prefix_cache_invariants(c)


# ── Z. exact physical refcount accounting ─────────────────────────────────────

def test_Z_exact_refcount_accounting():
    c = make_cache()
    write(c, "A", 8, 1.0)
    c.register_prefix("A", list(range(1, 9)))
    c.discover_and_share_prefix("B", list(range(1, 9)))
    c.discover_and_share_prefix("C", [1, 2, 3, 4, 9, 10, 11, 12])
    x = c.blocks_for_sequence("A")[0]  # A+B+C+cache = 4
    y = c.blocks_for_sequence("A")[1]  # A+B+cache = 3
    assert c.refcount_of(x) == 4
    assert c.refcount_of(y) == 3
    assert_prefix_cache_invariants(c)


# ── AA. cache statistics ──────────────────────────────────────────────────────

def test_AA_cache_statistics():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.register_prefix("A", [1, 2, 3, 4])
    c.discover_and_share_prefix("B", [1, 2, 3, 4])   # hit
    c.discover_and_share_prefix("Z", [99, 98, 97, 96])  # miss
    stats = c.cache_stats()
    assert stats["entries"] == 1
    assert stats["resident_blocks"] == 1
    assert stats["hits"] >= 1 and stats["misses"] >= 1
    assert stats["active_references"] == 2   # A + B on X
    c.free("A"); c.free("B")
    assert c.cache_stats()["reclaimable_blocks"] == 1
    c.evict_lru()
    assert c.cache_stats()["evictions"] == 1
    assert_prefix_cache_invariants(c)


# ── AB. concurrent lifecycle safety (single-lock, sequential proxy) ───────────

def test_AB_full_lifecycle_leak_free():
    c = make_cache()
    write(c, "A", 8, 10.0)
    c.register_prefix("A", list(range(1, 9)))
    c.discover_and_share_prefix("B", list(range(1, 9)))
    c._seq_lengths["B"] = 0
    c.append("B", kv(c, 1, 5.0))   # B COWs block 0
    c.free("A")
    c.free("B")
    # some blocks remain cache-resident; evict all
    while c.evict_lru() is not None:
        pass
    assert c.num_free_blocks() == c.num_blocks
    assert c.prefix_index_size() == 0
    assert c.refcount_map() == {}
    assert_prefix_cache_invariants(c)
