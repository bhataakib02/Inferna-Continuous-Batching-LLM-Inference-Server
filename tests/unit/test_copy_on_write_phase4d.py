"""Phase 4D — copy-on-write for shared KV blocks tests.

Scope: genuine COW. A write targeting a SHARED physical block (refcount > 1)
copies it to a NEW private block for the writer; other sharers keep the original
untouched. A write to a PRIVATE block (refcount == 1) proceeds directly with no
copy. NO eviction.

Evidence of a real copy (not aliasing) is always: DIFFERENT physical block id +
DIFFERENT tensor storage (data_ptr) + correct isolated K/V values.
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


def force_write_into_block0(cache, sid, fill):
    """Simulate a write that targets logical block 0 (which may be shared) by
    rewinding the sequence's written length to 0, then appending one token."""
    cache._seq_lengths[sid] = 0
    cache.append(sid, kv(cache, 1, fill))


def assert_refcount_equals_references(cache: PagedKVCache) -> None:
    # Phase 4E: refcount = active sequence references + cache residency reference.
    cache.assert_refcount_invariants()
    rc = cache.refcount_map()
    ref: dict[int, int] = {}
    for sid in list(cache._block_tables.keys()):
        for b in cache.blocks_for_sequence(sid):
            ref[b] = ref.get(b, 0) + 1
    for b in cache._cache_resident:
        ref[b] = ref.get(b, 0) + 1
    assert ref == rc, "refcount must equal active references + cache residency"


def diff_storage(cache, a, b) -> bool:
    for layer in range(cache.num_layers):
        if cache.physical_block_view(layer, a, "k").data_ptr() == cache.physical_block_view(layer, b, "k").data_ptr():
            return False
        if cache.physical_block_view(layer, a, "v").data_ptr() == cache.physical_block_view(layer, b, "v").data_ptr():
            return False
    return True


# ── A. private write does not COW ─────────────────────────────────────────────

def test_A_private_write_no_cow():
    c = make_cache()
    write(c, "A", 4, 1.0)
    x = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(x) == 1
    free_before = c.num_free_blocks()
    force_write_into_block0(c, "A", 5.0)
    assert c.blocks_for_sequence("A")[0] == x       # same block
    assert c.num_free_blocks() == free_before        # no allocation
    assert_refcount_equals_references(c)


# ── B/C/D/E. shared write triggers COW; distinct id + storage ─────────────────

def test_BCDE_shared_write_triggers_cow_distinct():
    c = make_cache()
    write(c, "S", 4, 10.0)
    x = c.blocks_for_sequence("S")[0]
    c.share_prefix_blocks("S", "T", 1)
    assert c.refcount_of(x) == 2
    force_write_into_block0(c, "T", 99.0)
    y = c.blocks_for_sequence("T")[0]
    assert y != x                                    # C: different physical id
    assert diff_storage(c, x, y)                     # D/E: different K and V storage
    assert_refcount_equals_references(c)


# ── F. copied KV initially equals original (before mutation observed) ─────────

def test_F_copy_initially_equals_original():
    # Verify the copy semantics directly via the primitive: after COW, the new
    # block equals the old block's contents (mutation happens afterward in append).
    c = make_cache()
    write(c, "S", 4, 10.0)
    x = c.blocks_for_sequence("S")[0]
    c.share_prefix_blocks("S", "T", 1)
    with c._lock:
        y = c._copy_on_write_block("T", 0)
    assert y != x
    for layer in range(c.num_layers):
        assert torch.equal(c.physical_block_view(layer, y, "k"),
                           c.physical_block_view(layer, x, "k"))
        assert torch.equal(c.physical_block_view(layer, y, "v"),
                           c.physical_block_view(layer, x, "v"))
    assert_refcount_equals_references(c)


# ── G/H. mutation affects only writer; other sharer sees original ─────────────

def test_GH_mutation_isolated():
    c = make_cache()
    write(c, "S", 4, 10.0)  # K=10, V=110
    x = c.blocks_for_sequence("S")[0]
    c.share_prefix_blocks("S", "T", 1)
    force_write_into_block0(c, "T", 99.0)  # T writes K=99, V=199 at slot 0
    y = c.blocks_for_sequence("T")[0]
    # G: writer sees mutation
    assert c.physical_block_view(0, y, "k")[0, 0, 0].item() == 99.0
    # H: other sharer sees original, unchanged
    assert torch.all(c.physical_block_view(0, x, "k") == 10.0)
    assert torch.all(c.physical_block_view(0, x, "v") == 110.0)
    assert torch.all(c.gather("S")[0][0] == 10.0)


# ── I/J. refcount transitions ─────────────────────────────────────────────────

def test_IJ_refcount_transitions():
    c = make_cache()
    write(c, "S", 4, 10.0)
    x = c.blocks_for_sequence("S")[0]
    c.share_prefix_blocks("S", "T", 1)
    assert c.refcount_of(x) == 2
    force_write_into_block0(c, "T", 99.0)
    y = c.blocks_for_sequence("T")[0]
    assert c.refcount_of(x) == 1   # I: old decremented
    assert c.refcount_of(y) == 1   # J: new is 1
    assert_refcount_equals_references(c)


# ── K. repeated writer mutations do not COW again ─────────────────────────────

def test_K_repeated_writes_no_recow():
    c = make_cache()
    write(c, "S", 4, 10.0)
    c.share_prefix_blocks("S", "T", 1)
    force_write_into_block0(c, "T", 1.0)
    y = c.blocks_for_sequence("T")[0]
    free_before = c.num_free_blocks()
    force_write_into_block0(c, "T", 2.0)  # y is private now -> no COW
    assert c.blocks_for_sequence("T")[0] == y
    assert c.num_free_blocks() == free_before
    assert_refcount_equals_references(c)


# ── L/M. three-way sharing + successive COW by different sharers ──────────────

def test_LM_multi_sharer_successive_cow():
    c = make_cache()
    write(c, "A", 4, 10.0)
    x = c.blocks_for_sequence("A")[0]
    c.share_prefix_blocks("A", "B", 1)
    c.share_prefix_blocks("A", "C", 1)
    assert c.refcount_of(x) == 3
    force_write_into_block0(c, "A", 1.0)
    y = c.blocks_for_sequence("A")[0]
    assert y != x and c.refcount_of(x) == 2 and c.refcount_of(y) == 1
    force_write_into_block0(c, "B", 2.0)
    z = c.blocks_for_sequence("B")[0]
    assert z not in (x, y) and c.refcount_of(x) == 1 and c.refcount_of(z) == 1
    assert len({x, y, z}) == 3
    # After A and B COW'd away, C is now the SOLE owner of X (refcount 1), so C's
    # write needs NO COW — it writes directly into its now-private X. This is the
    # correct successive-COW terminal behavior (COW only while shared).
    assert c.refcount_of(x) == 1
    force_write_into_block0(c, "C", 3.0)
    w = c.blocks_for_sequence("C")[0]
    assert w == x                       # no COW: C owned X privately
    assert c.refcount_of(x) == 1
    assert_refcount_equals_references(c)


# ── N/O. COW capacity exhaustion fails cleanly ────────────────────────────────

def test_NO_cow_capacity_exhaustion_clean():
    c = make_cache(num_blocks=2)
    write(c, "S", 4, 10.0)               # uses 1 block (X)
    x = c.blocks_for_sequence("S")[0]
    c.share_prefix_blocks("S", "T", 1)   # X refcount 2
    c.allocate("Z", 1)                   # consume the last free block
    assert c.num_free_blocks() == 0
    rc_before = c.refcount_map()
    c._seq_lengths["T"] = 0
    with pytest.raises(PagedKVCacheError, match="exhaust|free block"):
        c.append("T", kv(c, 1, 99.0))
    # unchanged: T still on X, refcount unchanged, data intact, no leak
    assert c.blocks_for_sequence("T")[0] == x
    assert c.refcount_of(x) == 2
    assert c.refcount_map() == rc_before
    assert torch.all(c.physical_block_view(0, x, "k") == 10.0)
    assert c.num_free_blocks() == 0
    assert_refcount_equals_references(c)


# ── O(rollback). copy failure returns reserved block, no state change ─────────

def test_O_copy_failure_rolls_back(monkeypatch):
    c = make_cache()
    write(c, "S", 4, 10.0)
    x = c.blocks_for_sequence("S")[0]
    c.share_prefix_blocks("S", "T", 1)
    free_before = c.num_free_blocks()
    rc_before = c.refcount_map()

    # Inject a copy failure by monkeypatching the K tensor's copy path via a
    # wrapper that raises on the first copy_. We patch torch.Tensor.copy_ only
    # within this test scope.
    orig_copy = torch.Tensor.copy_
    calls = {"n": 0}

    def boom(self, other, *a, **kw):
        calls["n"] += 1
        raise RuntimeError("injected copy failure")

    monkeypatch.setattr(torch.Tensor, "copy_", boom, raising=True)
    with pytest.raises(RuntimeError, match="injected copy failure"):
        with c._lock:
            c._copy_on_write_block("T", 0)
    monkeypatch.setattr(torch.Tensor, "copy_", orig_copy, raising=True)

    # Reserved block returned; table/refcounts unchanged.
    assert c.num_free_blocks() == free_before
    assert c.refcount_map() == rc_before
    assert c.blocks_for_sequence("T")[0] == x
    assert_refcount_equals_references(c)


# ── P/Q/R/S. COW + free (both orders), reclaim, no duplicate free ─────────────

def test_PQRS_cow_then_free_both_orders():
    for order in (("A", "B"), ("B", "A")):
        c = make_cache()
        write(c, "A", 4, 10.0)
        x = c.blocks_for_sequence("A")[0]
        c.share_prefix_blocks("A", "B", 1)
        force_write_into_block0(c, "A", 1.0)  # A COWs -> Y; B keeps X
        y = c.blocks_for_sequence("A")[0]
        assert y != x and c.refcount_of(x) == 1 and c.refcount_of(y) == 1
        first, second = order
        c.free(first)
        c.free(second)
        assert c.num_free_blocks() == c.num_blocks         # R: all reclaimed
        assert c.refcount_map() == {}
        assert len(set(c._free_blocks)) == len(c._free_blocks)  # S: no duplicates
        assert_refcount_equals_references(c)


# ── T/U. prefix index stays on original; COW block not indexed ────────────────

def test_TU_prefix_index_stays_on_original():
    c = make_cache()
    write(c, "A", 4, 10.0)
    c.register_prefix("A", [1, 2, 3, 4])
    x = c.blocks_for_sequence("A")[0]
    c.discover_and_share_prefix("B", [1, 2, 3, 4])
    assert c.refcount_of(x) == 3  # A + B + cache residency (Phase 4E)
    force_write_into_block0(c, "B", 99.0)  # B COWs -> Y
    y = c.blocks_for_sequence("B")[0]
    assert c.refcount_of(x) == 2  # A + cache (B left via COW)
    key = c.block_hash([1, 2, 3, 4])
    assert c.prefix_index_map()[key] == x  # T: index still on original X
    assert y not in c.prefix_index_map().values()  # U: COW block not indexed
    assert c.lookup_prefix([1, 2, 3, 4]) == [x]
    c.assert_prefix_index_invariants()


# ── V. reset clears all COW state ─────────────────────────────────────────────

def test_V_reset_clears_state():
    c = make_cache()
    write(c, "A", 4, 10.0)
    c.share_prefix_blocks("A", "B", 1)
    force_write_into_block0(c, "B", 1.0)
    c.reset()
    assert c.num_free_blocks() == c.num_blocks
    assert c.refcount_map() == {}
    assert c.ownership_map() == {}
    assert c.prefix_index_size() == 0
    assert_refcount_equals_references(c)


# ── W. append after shared prefix works (normal path, no COW) ─────────────────

def test_W_append_after_shared_prefix_no_cow():
    c = make_cache()
    write(c, "A", 4, 1.0)
    c.share_prefix_blocks("A", "B", 1)  # B length=4 (shared complete block)
    shared = c.blocks_for_sequence("B")[0]
    free_before = c.num_free_blocks()
    c.append("B", kv(c, 1, 9.0))         # token 5 -> NEW private block, no COW
    newb = c.blocks_for_sequence("B")[1]
    assert newb != shared and c.refcount_of(newb) == 1
    assert c.refcount_of(shared) == 2                       # shared untouched
    assert c.num_free_blocks() == free_before - 1           # only suffix allocated
    assert torch.all(c.gather("A")[0][0] == 1.0)
    assert_refcount_equals_references(c)


# ── X. partial-block behavior: COW only on actual shared-block write ──────────

def test_X_partial_block_cow_only_on_shared_write():
    c = make_cache()
    write(c, "A", 6, 1.0)  # 1 complete block + partial [5,6]
    c.share_prefix_blocks("A", "B", 1)  # only the complete block is shared
    # B continues its partial private block: appending does NOT COW (B's write
    # position is in its own private region, not the shared block).
    # Give B its own partial content beyond the shared prefix.
    c.append("B", kv(c, 2, 2.0))  # B: positions 4,5 -> new private block
    private = c.blocks_for_sequence("B")[1]
    assert c.refcount_of(private) == 1
    assert c.refcount_of(c.blocks_for_sequence("B")[0]) == 2  # shared complete block
    assert_refcount_equals_references(c)


# ── Y. refcount equals sequence references throughout ─────────────────────────

def test_Y_refcount_equals_references():
    c = make_cache()
    write(c, "A", 8, 10.0)
    c.share_prefix_blocks("A", "B", 2)
    force_write_into_block0(c, "A", 1.0)   # A COWs block 0
    assert_refcount_equals_references(c)
    c.free("A")
    assert_refcount_equals_references(c)
    c.free("B")
    assert_refcount_equals_references(c)


# ── Z. tensor data isolation (all layers) ─────────────────────────────────────

def test_Z_data_isolation_all_layers():
    c = make_cache(num_layers=3)
    write(c, "S", 4, 10.0)
    x = c.blocks_for_sequence("S")[0]
    c.share_prefix_blocks("S", "T", 1)
    force_write_into_block0(c, "T", 77.0)
    y = c.blocks_for_sequence("T")[0]
    for layer in range(c.num_layers):
        # original untouched in every layer
        assert torch.all(c.physical_block_view(layer, x, "k") == 10.0 + layer * 0.01)
        assert torch.all(c.physical_block_view(layer, x, "v") == 110.0 + layer * 0.01)
        # writer's copy mutated at slot 0 in every layer
        assert c.physical_block_view(layer, y, "k")[0, 0, 0].item() == pytest.approx(77.0 + layer * 0.01, abs=1e-4)


# ── AA. all-layer K/V copy (primitive-level) ──────────────────────────────────

def test_AA_all_layer_kv_copy():
    c = make_cache(num_layers=4)
    write(c, "S", 4, 5.0)
    x = c.blocks_for_sequence("S")[0]
    c.share_prefix_blocks("S", "T", 1)
    with c._lock:
        y = c._copy_on_write_block("T", 0)
    for layer in range(c.num_layers):
        assert torch.equal(c.physical_block_view(layer, y, "k"), c.physical_block_view(layer, x, "k"))
        assert torch.equal(c.physical_block_view(layer, y, "v"), c.physical_block_view(layer, x, "v"))
    # distinct storage in every layer
    assert diff_storage(c, x, y)


# ── AB. lifecycle safety (ordered COW + share + index + free) ─────────────────

def test_AB_full_lifecycle():
    c = make_cache()
    write(c, "A", 8, 10.0)
    c.register_prefix("A", list(range(1, 9)))
    c.discover_and_share_prefix("B", list(range(1, 9)))   # B shares both blocks
    x0 = c.blocks_for_sequence("A")[0]
    force_write_into_block0(c, "B", 1.0)                  # B COWs block 0
    assert c.blocks_for_sequence("B")[0] != x0
    assert c.refcount_of(x0) == 2                          # A + cache (Phase 4E)
    c.assert_prefix_index_invariants()
    c.free("A")   # A gone; x0 stays CACHE-RESIDENT (cache ref) until eviction
    assert c.refcount_of(x0) == 1 and c.is_cache_resident(x0)
    c.free("B")
    # evict remaining cache-resident blocks to reclaim everything
    while c.evict_lru() is not None:
        pass
    assert c.num_free_blocks() == c.num_blocks
    assert c.prefix_index_size() == 0
    assert_refcount_equals_references(c)
