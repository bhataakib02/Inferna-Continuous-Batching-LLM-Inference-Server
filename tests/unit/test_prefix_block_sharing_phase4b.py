"""Phase 4B — prefix block sharing tests.

Scope: GENUINE physical KV block sharing between sequences (refcount > 1), full
immutable blocks only. Shared-block writes were REJECTED in Phase 4B; tests N/O
were updated in Phase 4D where writes into shared blocks are handled by
copy-on-write instead (see their docstrings). NO eviction, NO persistent prefix
cache in this suite.

Every sharing assertion inspects the REAL physical state: the SAME physical
block id in both sequences' block tables AND the SAME tensor storage
(``data_ptr``) — never "two tensors with equal values" (that would be copying,
which these tests explicitly reject as evidence of sharing).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.kv_cache.paged_cache import PagedKVCache, PagedKVCacheError


def make_cache(num_blocks=12, block_size=4, num_layers=2, num_heads=2, head_dim=3):
    return PagedKVCache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
    )


def kv(cache, n, fill):
    """Deterministic per-layer (k, v) new-token tensors, identifiable by fill."""
    out = []
    for layer in range(cache.num_layers):
        base = float(fill) + layer * 0.01
        k = torch.full((n, cache.num_heads, cache.head_dim), base)
        v = torch.full((n, cache.num_heads, cache.head_dim), base + 100.0)
        out.append((k, v))
    return out


def write_seq(cache, sid, n_tokens, fill):
    """Allocate + append n_tokens of deterministic KV for a fresh sequence."""
    cache.allocate(sid, 0)
    cache.append(sid, kv(cache, n_tokens, fill))


def assert_refcount_equals_references(cache: PagedKVCache) -> None:
    """The extended Phase 4B invariant: refcount_of(b) == number of sequence
    block-table references to b (>= 2 means shared). Not weakened — generalized
    from Phase 4A's 'exactly 1'."""
    cache.assert_refcount_invariants()  # structural invariants (free/owned/conservation)
    rc = cache.refcount_map()
    ref_from_tables: dict[int, int] = {}
    for sid in list(cache._block_tables.keys()):
        for b in cache.blocks_for_sequence(sid):
            ref_from_tables[b] = ref_from_tables.get(b, 0) + 1
    assert ref_from_tables == rc, "refcount must equal actual block-table references"


def same_storage(cache, layer, block_a, block_b, which="k") -> bool:
    return (cache.physical_block_view(layer, block_a, which).data_ptr()
            == cache.physical_block_view(layer, block_b, which).data_ptr())


# ── A. private block starts at refcount 1 ─────────────────────────────────────

def test_A_private_block_refcount_one():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    for b in c.blocks_for_sequence("A"):
        assert c.refcount_of(b) == 1
    assert_refcount_equals_references(c)


# ── B. sharing one block: 1 -> 2 ──────────────────────────────────────────────

def test_B_share_one_block_refcount_two():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    x = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(x) == 1
    c.share_prefix_blocks("A", "B", 1)
    assert c.refcount_of(x) == 2
    assert_refcount_equals_references(c)


# ── C. sharing multiple blocks: each 1 -> 2 ───────────────────────────────────

def test_C_share_multiple_blocks_each_two():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)  # 2 complete blocks
    ablk = list(c.blocks_for_sequence("A"))
    c.share_prefix_blocks("A", "B", 2)
    for b in ablk:
        assert c.refcount_of(b) == 2
    assert_refcount_equals_references(c)


# ── D. physical block ID identical for both sequences ─────────────────────────

def test_D_same_physical_block_ids():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)
    c.share_prefix_blocks("A", "B", 2)
    for i in range(2):
        assert c.physical_for_logical("A", i) == c.physical_for_logical("B", i)
    assert c.blocks_for_sequence("A")[:2] == c.blocks_for_sequence("B")[:2]


# ── E. tensor storage identity is identical (not copied) ──────────────────────

def test_E_same_tensor_storage_identity():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)
    c.share_prefix_blocks("A", "B", 2)
    for i in range(2):
        pa = c.physical_for_logical("A", i)
        pb = c.physical_for_logical("B", i)
        for layer in range(c.num_layers):
            assert same_storage(c, layer, pa, pb, "k")
            assert same_storage(c, layer, pa, pb, "v")


# ── F. shared data readable by both sequences ─────────────────────────────────

def test_F_shared_data_readable_by_both():
    c = make_cache()
    write_seq(c, "A", 8, 3.0)
    c.share_prefix_blocks("A", "B", 2)
    ga, gb = c.gather("A"), c.gather("B")
    for layer in range(c.num_layers):
        assert torch.equal(ga[layer][0], gb[layer][0])
        assert torch.equal(ga[layer][1], gb[layer][1])
        assert torch.all(ga[layer][0] == 3.0 + layer * 0.01)


# ── G/H/I/J. release semantics ────────────────────────────────────────────────

def test_GHIJ_release_semantics_and_free_list():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    c.share_prefix_blocks("A", "B", 1)
    x = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(x) == 2
    c.free("A")                       # G: 2 -> 1
    assert c.refcount_of(x) == 1
    assert x not in c._free_blocks    # I: not reclaimed while referenced
    c.free("B")                       # H: 1 -> 0
    assert c.refcount_of(x) == 0
    assert x in c._free_blocks        # I: reclaimed at zero
    assert len(set(c._free_blocks)) == len(c._free_blocks)  # J: no duplicates
    assert_refcount_equals_references(c)


# ── K. different suffixes: only common complete blocks shared ─────────────────

def test_K_different_suffix_only_common_block_shared():
    c = make_cache()
    a_tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    b_tokens = [1, 2, 3, 4, 9, 10, 11, 12]
    write_seq(c, "A", 8, 1.0)
    n = c.matching_complete_prefix_blocks(a_tokens, b_tokens)
    assert n == 1
    c.share_prefix_blocks("A", "B", n)
    # B then privately allocates + writes its divergent second block.
    c.append("B", kv(c, 4, 2.0))  # B length 4 -> 8, new private block
    x = c.physical_for_logical("A", 0)
    assert c.physical_for_logical("B", 0) == x and c.refcount_of(x) == 2
    y = c.physical_for_logical("A", 1)
    z = c.physical_for_logical("B", 1)
    assert y != z
    assert c.refcount_of(y) == 1 and c.refcount_of(z) == 1
    assert_refcount_equals_references(c)


# ── L. partial final block NOT shared ─────────────────────────────────────────

def test_L_partial_block_not_shared():
    c = make_cache()
    write_seq(c, "A", 6, 1.0)  # 1 complete block + partial [5,6]
    assert c._full_blocks_of("A") == 1
    with pytest.raises(PagedKVCacheError, match="COMPLETE"):
        c.share_prefix_blocks("A", "B", 2)   # cannot share the partial block
    # sharing only the complete block is fine
    c.share_prefix_blocks("A", "B", 1)
    assert c.refcount_of(c.blocks_for_sequence("A")[0]) == 2
    assert_refcount_equals_references(c)


# ── M. append after shared prefix is safe (new private block) ─────────────────

def test_M_append_after_shared_prefix_uses_private_block():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    c.share_prefix_blocks("A", "B", 1)
    shared = c.blocks_for_sequence("B")[0]
    c.append("B", kv(c, 1, 9.0))  # token 5 -> new private block
    assert c.sequence_length("B") == 5
    newb = c.blocks_for_sequence("B")[1]
    assert newb != shared and c.refcount_of(newb) == 1
    assert c.refcount_of(shared) == 2                 # shared untouched
    assert torch.all(c.gather("A")[0][0] == 1.0)      # A's prefix intact
    assert_refcount_equals_references(c)


# ── N. mutation of an already-shared block is rejected ────────────────────────

def test_N_shared_block_write_triggers_cow_phase4d():
    """UPDATED for Phase 4D: what Phase 4B REJECTED (writing into a shared block)
    is now handled by copy-on-write. A write that targets a shared block copies
    it to a new private block for the writer instead of raising. The writer ends
    up on a DIFFERENT physical block; the original is untouched for the other
    sharer. (Phase 4B's rejection assertion is intentionally replaced — this is
    the 4B->4D behavior progression, not a weakened assertion.)"""
    c = make_cache()
    write_seq(c, "S", 4, 5.0)
    c.share_prefix_blocks("S", "T", 1)  # block 0 shared, T length=4
    x = c.physical_for_logical("S", 0)
    assert c.refcount_of(x) == 2
    # Force a write that targets the shared block (simulate a write at position 0).
    c._seq_lengths["T"] = 0
    c.append("T", kv(c, 1, 7.0))        # COW, no exception
    y = c.physical_for_logical("T", 0)
    assert y != x                        # writer moved to a new private block
    assert c.refcount_of(x) == 1 and c.refcount_of(y) == 1
    assert_refcount_equals_references(c)


# ── O. COW write isolates data (original preserved for other sharer) ──────────

def test_O_cow_write_preserves_original_data_phase4d():
    """UPDATED for Phase 4D: the write succeeds via COW and mutates only the
    writer's private copy; the original shared block's data is preserved for the
    other sharer."""
    c = make_cache()
    write_seq(c, "S", 4, 5.0)
    c.share_prefix_blocks("S", "T", 1)
    x = c.physical_for_logical("S", 0)
    c._seq_lengths["T"] = 0
    c.append("T", kv(c, 1, 7.0))         # COW
    # S (original) still sees 5.0; T's copy has the mutation at slot 0.
    assert torch.all(c.physical_block_view(0, x, "k") == 5.0)
    y = c.physical_for_logical("T", 0)
    assert c.physical_block_view(0, y, "k")[0, 0, 0].item() == 7.0
    assert torch.all(c.gather("S")[0][0] == 5.0)
    assert_refcount_equals_references(c)


# ── P. failed sharing leaves state unchanged (rollback) ───────────────────────

def test_P_failed_sharing_rollback():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)  # 2 complete blocks
    ablk = list(c.blocks_for_sequence("A"))
    rc_before = c.refcount_map()
    free_before = c.num_free_blocks()
    # Request more complete blocks than exist -> rejected, nothing shared.
    with pytest.raises(PagedKVCacheError, match="COMPLETE"):
        c.share_prefix_blocks("A", "B", 3)
    assert c.refcount_map() == rc_before
    assert c.num_free_blocks() == free_before
    assert not c.has_sequence("B")
    for b in ablk:
        assert c.refcount_of(b) == 1
    assert_refcount_equals_references(c)


# ── Q. invalid block ids rejected (via source validation) ─────────────────────

def test_Q_invalid_and_unknown_source_rejected():
    c = make_cache()
    with pytest.raises(PagedKVCacheError, match="no allocation"):
        c.share_prefix_blocks("ghost", "B", 1)
    with pytest.raises(PagedKVCacheError, match="out of range"):
        c.refcount_of(999)


# ── R. sharing a free/never-written source rejected ───────────────────────────

def test_R_share_free_or_empty_source_rejected():
    c = make_cache()
    c.allocate("A", 0)  # exists but no complete blocks
    with pytest.raises(PagedKVCacheError, match="COMPLETE"):
        c.share_prefix_blocks("A", "B", 1)
    assert not c.has_sequence("B")
    assert_refcount_equals_references(c)


# ── S. sharing into a target that already has an allocation is rejected ───────

def test_S_target_with_existing_allocation_rejected_no_corruption():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    write_seq(c, "B", 4, 2.0)  # B already has its own allocation
    x = c.blocks_for_sequence("A")[0]
    rc_before = c.refcount_of(x)
    with pytest.raises(PagedKVCacheError, match="already has an allocation"):
        c.share_prefix_blocks("A", "B", 1)
    assert c.refcount_of(x) == rc_before == 1  # no corruption
    assert_refcount_equals_references(c)


# ── T. three sequences share one block: refcount 3, staged release ────────────

def test_T_three_way_sharing():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    x = c.blocks_for_sequence("A")[0]
    c.share_prefix_blocks("A", "B", 1)
    c.share_prefix_blocks("A", "C", 1)
    assert c.refcount_of(x) == 3
    assert set(c.sharers_of(x)) == {"A", "B", "C"}
    c.free("A"); assert c.refcount_of(x) == 2
    c.free("B"); assert c.refcount_of(x) == 1
    c.free("C"); assert c.refcount_of(x) == 0 and x in c._free_blocks
    assert_refcount_equals_references(c)


# ── U. physical conservation under sharing ────────────────────────────────────

def test_U_conservation_under_sharing():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)
    alloc_before = len(c.ownership_map())
    free_before = c.num_free_blocks()
    c.share_prefix_blocks("A", "B", 2)
    # Sharing changes only refcounts, not the allocated/free physical counts.
    assert len(c.ownership_map()) == alloc_before
    assert c.num_free_blocks() == free_before
    assert c.free_blocks() + len(c.ownership_map()) == c.num_blocks
    assert_refcount_equals_references(c)


# ── V. refcount == actual references (explicit) ───────────────────────────────

def test_V_refcount_equals_references():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)
    c.share_prefix_blocks("A", "B", 2)
    c.share_prefix_blocks("A", "C", 1)
    x = c.blocks_for_sequence("A")[0]
    y = c.blocks_for_sequence("A")[1]
    assert c.refcount_of(x) == 3 == len(c.sharers_of(x))
    assert c.refcount_of(y) == 2 == len(c.sharers_of(y))
    assert_refcount_equals_references(c)


# ── W. reset clears all sharing metadata ──────────────────────────────────────

def test_W_reset_clears_sharing():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)
    c.share_prefix_blocks("A", "B", 2)
    c.reset()
    assert c.num_free_blocks() == c.num_blocks
    assert c.refcount_map() == {}
    assert c.ownership_map() == {}
    for b in range(c.num_blocks):
        assert c.refcount_of(b) == 0
    assert_refcount_equals_references(c)


# ── X. block reuse after all references gone starts at refcount 1 ─────────────

def test_X_reuse_after_all_references_starts_at_one():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    c.share_prefix_blocks("A", "B", 1)
    x = c.blocks_for_sequence("A")[0]
    c.free("A"); c.free("B")
    assert c.refcount_of(x) == 0 and x in c._free_blocks
    nb = c.allocate("D", 1)[0]
    assert c.refcount_of(nb) == 1  # fresh, no stale sharing metadata
    assert len(c.sharers_of(nb)) == 1
    assert_refcount_equals_references(c)


# ── §23 deterministic prefix patterns ─────────────────────────────────────────

def test_prefix_pattern_case1_identical():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    n = c.matching_complete_prefix_blocks([1, 2, 3, 4], [1, 2, 3, 4])
    assert n == 1
    c.share_prefix_blocks("A", "B", n)
    assert c.blocks_for_sequence("A") == c.blocks_for_sequence("B")


def test_prefix_pattern_case2_one_shared_one_private():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)
    n = c.matching_complete_prefix_blocks([1, 2, 3, 4, 5, 6, 7, 8],
                                          [1, 2, 3, 4, 9, 10, 11, 12])
    assert n == 1
    c.share_prefix_blocks("A", "B", n)
    c.append("B", kv(c, 4, 2.0))
    assert c.physical_for_logical("A", 1) != c.physical_for_logical("B", 1)


def test_prefix_pattern_case3_partial_second_block_private():
    c = make_cache()
    write_seq(c, "A", 6, 1.0)  # 1 complete + partial
    n = c.matching_complete_prefix_blocks([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 9])
    assert n == 1  # only the complete first block
    c.share_prefix_blocks("A", "B", n)
    assert c.refcount_of(c.blocks_for_sequence("A")[0]) == 2


def test_prefix_pattern_case4_no_sharing():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    n = c.matching_complete_prefix_blocks([1, 2, 3, 4], [9, 10, 11, 12])
    assert n == 0
    assert c.share_prefix_blocks("A", "B", n) == []
    assert not c.has_sequence("B")


def test_prefix_pattern_case5_three_identical():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    x = c.blocks_for_sequence("A")[0]
    c.share_prefix_blocks("A", "B", 1)
    c.share_prefix_blocks("A", "C", 1)
    assert c.refcount_of(x) == 3
    for sid in ("A", "B", "C"):
        assert c.physical_for_logical(sid, 0) == x


# ── §24 negative tests: capacity exhaustion during sharing ────────────────────

def test_capacity_exhaustion_does_not_affect_sharing_counts():
    # Sharing does not consume free blocks, so it succeeds even at zero free.
    c = make_cache(num_blocks=2, block_size=4)
    write_seq(c, "A", 8, 1.0)  # uses both blocks
    assert c.num_free_blocks() == 0
    c.share_prefix_blocks("A", "B", 2)  # pure refcount increment, no free needed
    for b in c.blocks_for_sequence("A"):
        assert c.refcount_of(b) == 2
    assert c.num_free_blocks() == 0
    assert_refcount_equals_references(c)


def test_double_free_of_shared_sequence_is_safe():
    c = make_cache()
    write_seq(c, "A", 4, 1.0)
    c.share_prefix_blocks("A", "B", 1)
    x = c.blocks_for_sequence("A")[0]
    c.free("B"); c.free("B")  # double free of B is a no-op
    assert c.refcount_of(x) == 1  # A still references it, not over-decremented
    assert_refcount_equals_references(c)


def test_share_matching_prefix_convenience():
    c = make_cache()
    write_seq(c, "A", 8, 1.0)
    shared = c.share_matching_prefix(
        "A", "B", [1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 9, 10, 11, 12]
    )
    assert len(shared) == 1
    assert c.refcount_of(shared[0]) == 2
    assert_refcount_equals_references(c)


def test_block_hash_is_deterministic():
    c = make_cache()
    h1 = c.block_hash([1, 2, 3, 4])
    h2 = c.block_hash([1, 2, 3, 4])
    h3 = c.block_hash([1, 2, 3, 5])
    assert h1 == h2 and h1 != h3
    # chaining changes the hash
    assert c.block_hash([5, 6, 7, 8], parent_hash=h1) != c.block_hash([5, 6, 7, 8])
