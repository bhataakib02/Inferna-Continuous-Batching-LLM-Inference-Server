"""Phase 4A — reference-counted physical KV block ownership tests.

Scope: ONLY reference counting on physical blocks inside PagedKVCache. There is
NO prefix sharing, NO copy-on-write, NO eviction in Phase 4A, so every allocated
block has refcount exactly 1 and released blocks transition 1 -> 0 and return to
the free pool. These tests establish the counting foundation for future sharing
WITHOUT implementing sharing.

All tests inspect the REAL physical cache state (refcount_map / refcount_of /
ownership_map / blocks_for_sequence / _free_blocks) and, where relevant, the
actual K/V tensor storage — never fake integer-only bookkeeping decoupled from
the physical allocator.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.kv_cache.paged_cache import PagedKVCache, PagedKVCacheError


def make_cache(num_blocks=8, block_size=4, num_layers=2, num_heads=2, head_dim=3):
    return PagedKVCache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
    )


def new_kv(cache, num_tokens, fill=None):
    """Per-layer (k, v) new-token tensors shaped (num_tokens, heads, dim)."""
    out = []
    for layer in range(cache.num_layers):
        if fill is None:
            k = torch.randn(num_tokens, cache.num_heads, cache.head_dim)
            v = torch.randn(num_tokens, cache.num_heads, cache.head_dim)
        else:
            base = float(fill) + layer * 0.01
            k = torch.full((num_tokens, cache.num_heads, cache.head_dim), base)
            v = torch.full((num_tokens, cache.num_heads, cache.head_dim), base + 100.0)
        out.append((k, v))
    return out


# ── Reusable invariant assertion (Section 21) ────────────────────────────────

def assert_refcount_invariants(cache: PagedKVCache) -> None:
    """Verify the Phase 4A reference-count invariants against the live physical
    cache. Cross-checks the cache's own assert_refcount_invariants() plus the
    per-sequence mapping so the reference count equals the number of block-table
    references (Phase 4A: exactly 1 per allocated block)."""
    # The cache's built-in structural invariants.
    cache.assert_refcount_invariants()

    free = set(cache._free_blocks)
    rc = cache.refcount_map()
    owners = cache.ownership_map()

    # every free block has refcount 0 (absent); no duplicate free entries
    assert len(free) == len(cache._free_blocks)
    for b in free:
        assert cache.refcount_of(b) == 0
        assert b not in rc
        assert b not in owners

    # every allocated block has refcount >= 1 and is not free; no negative
    for b, count in rc.items():
        assert count >= 1
        assert b not in free
        assert b in owners

    # conservation
    assert len(free) + len(rc) == cache.num_blocks
    assert len(free) == cache.num_blocks - len(rc)

    # Phase 4A: refcount equals the number of sequence block-table references.
    ref_from_tables: dict[int, int] = {}
    for sid in list(cache._block_tables.keys()):
        for blk in cache.blocks_for_sequence(sid):
            ref_from_tables[blk] = ref_from_tables.get(blk, 0) + 1
    assert ref_from_tables == rc, (
        "refcount must equal the number of block-table references"
    )
    # No sharing yet: every allocated block referenced by exactly one sequence.
    for b, count in rc.items():
        assert count == 1, f"Phase 4A expects single-owner refcount 1, got {count} for block {b}"


# ── A. Initial state ──────────────────────────────────────────────────────────

def test_A_initial_state_all_free_refcount_zero():
    c = make_cache(num_blocks=8)
    assert c.num_free_blocks() == 8
    assert c.refcount_map() == {}
    for b in range(8):
        assert c.refcount_of(b) == 0
    assert_refcount_invariants(c)


# ── B. Single allocation ──────────────────────────────────────────────────────

def test_B_single_allocation_sets_refcount_one():
    c = make_cache(num_blocks=8)
    blks = c.allocate("A", 1)
    assert len(blks) == 1
    assert c.num_free_blocks() == 7
    assert c.refcount_of(blks[0]) == 1
    assert_refcount_invariants(c)


# ── C. Multiple allocation ─────────────────────────────────────────────────────

def test_C_multiple_allocation_each_refcount_one():
    c = make_cache(num_blocks=8)
    blks = c.allocate("A", 3)
    assert len(set(blks)) == 3
    for b in blks:
        assert c.refcount_of(b) == 1
    assert c.num_free_blocks() == 5
    assert_refcount_invariants(c)


# ── D. Sequence growth ─────────────────────────────────────────────────────────

def test_D_growth_preserves_existing_refcounts():
    c = make_cache(num_blocks=8)
    c.allocate("A", 2)
    before = list(c.blocks_for_sequence("A"))
    for b in before:
        assert c.refcount_of(b) == 1
    c.allocate("A", 1)  # grow
    after = list(c.blocks_for_sequence("A"))
    # existing blocks unchanged, in the same order/position
    assert after[:2] == before
    for b in before:
        assert c.refcount_of(b) == 1  # unchanged, not reset/duplicated
    assert c.refcount_of(after[2]) == 1  # new block gets 1
    assert_refcount_invariants(c)


def test_D_growth_via_append_preserves_refcounts():
    c = make_cache(num_blocks=8, block_size=4)
    c.allocate("A", 0)
    c.append("A", new_kv(c, 4))          # 1 block
    b0 = c.blocks_for_sequence("A")[0]
    assert c.refcount_of(b0) == 1
    c.append("A", new_kv(c, 5))          # grow to 9 tokens -> 3 blocks
    blks = c.blocks_for_sequence("A")
    assert blks[0] == b0 and c.refcount_of(b0) == 1
    for b in blks:
        assert c.refcount_of(b) == 1
    assert_refcount_invariants(c)


# ── E. Sequence completion (release) ───────────────────────────────────────────

def test_E_completion_release_all_one_to_zero():
    c = make_cache(num_blocks=8)
    c.allocate("A", 3)
    blks = list(c.blocks_for_sequence("A"))
    for b in blks:
        assert c.refcount_of(b) == 1
    c.free("A")
    for b in blks:
        assert c.refcount_of(b) == 0
    assert c.num_free_blocks() == 8
    assert c.refcount_map() == {}
    assert_refcount_invariants(c)


# ── F. Cancellation (same invariant — free path is shared) ─────────────────────

def test_F_cancellation_release_via_free_path():
    # Cancellation in production routes through the same PagedKVCache.free path
    # (scheduler eviction -> on_evict -> engine.evict_kv_cache -> free). Here we
    # exercise that release directly.
    c = make_cache(num_blocks=8)
    c.allocate("A", 2)
    blks = list(c.blocks_for_sequence("A"))
    c.free("A")   # the terminal/eviction path for a cancelled sequence
    for b in blks:
        assert c.refcount_of(b) == 0
    assert c.num_free_blocks() == 8
    assert_refcount_invariants(c)


# ── G. Failure (same invariant) ────────────────────────────────────────────────

def test_G_failure_release_same_invariant():
    c = make_cache(num_blocks=8)
    c.allocate("A", 2)
    blks = list(c.blocks_for_sequence("A"))
    c.free("A")   # failed sequence is freed via the same path
    for b in blks:
        assert c.refcount_of(b) == 0
    assert_refcount_invariants(c)


# ── H. Double release ──────────────────────────────────────────────────────────

def test_H_double_release_no_negative_no_duplicate_free():
    c = make_cache(num_blocks=8)
    c.allocate("A", 3)
    c.free("A")
    after = c.num_free_blocks()
    dup_check = len(set(c._free_blocks)) == len(c._free_blocks)
    assert dup_check
    c.free("A")  # second free: idempotent no-op
    assert c.num_free_blocks() == after == 8
    assert len(set(c._free_blocks)) == len(c._free_blocks)  # no duplicate entries
    for b in range(8):
        assert c.refcount_of(b) == 0  # never negative
    assert_refcount_invariants(c)


def test_H_release_block_primitive_never_negative():
    c = make_cache(num_blocks=4)
    blk = c.allocate("A", 1)[0]
    # Release through the real free() path (which pops the block table), so the
    # table and refcount stay consistent — this is how release happens in
    # production. The block goes 1 -> 0 and is reclaimed.
    c.free("A")
    assert c.refcount_of(blk) == 0
    assert_refcount_invariants(c)
    # The low-level primitive must never go negative even if called again on an
    # already-free block (double-release guard at the primitive level).
    with c._lock:
        assert c._release_block(blk) == 0
        assert c._release_block(blk) == 0
    assert c.refcount_of(blk) == 0
    assert_refcount_invariants(c)


# ── I. Exhaustion (failed allocation leaves state unchanged) ───────────────────

def test_I_failed_allocation_leaves_state_unchanged():
    c = make_cache(num_blocks=4)
    c.allocate("A", 4)  # exhaust
    free_before = c.num_free_blocks()
    rc_before = c.refcount_map()
    owner_before = c.ownership_map()
    with pytest.raises(PagedKVCacheError, match="Cannot allocate"):
        c.allocate("B", 1)
    assert c.num_free_blocks() == free_before == 0
    assert c.refcount_map() == rc_before      # no phantom refcount
    assert c.ownership_map() == owner_before  # no phantom owner
    assert not c.has_sequence("B")            # no phantom sequence reference
    assert_refcount_invariants(c)


# ── J. Conservation after every transition ─────────────────────────────────────

def test_J_conservation_through_full_lifecycle():
    c = make_cache(num_blocks=8, block_size=4)
    assert_refcount_invariants(c)
    c.allocate("A", 0); assert_refcount_invariants(c)
    c.append("A", new_kv(c, 4)); assert_refcount_invariants(c)
    c.append("A", new_kv(c, 5)); assert_refcount_invariants(c)   # grow
    c.allocate("B", 2); assert_refcount_invariants(c)
    c.free("A"); assert_refcount_invariants(c)
    c.allocate("C", 3); assert_refcount_invariants(c)            # reuse A's freed
    c.free("B"); assert_refcount_invariants(c)
    c.free("C"); assert_refcount_invariants(c)
    assert c.num_free_blocks() == 8
    assert c.refcount_map() == {}


# ── K. Physical KV correctness (refcount is metadata only) ─────────────────────

def test_K_refcount_does_not_alter_kv_tensor_values():
    c = make_cache(num_blocks=8, block_size=4, num_layers=2, num_heads=2, head_dim=3)
    c.allocate("A", 0)
    kv = new_kv(c, 4, fill=42.0)
    c.append("A", kv)
    # refcount is set, but KV values must be exactly what was written.
    phys0 = c.physical_for_logical("A", 0)
    assert c.refcount_of(phys0) == 1
    for layer in range(c.num_layers):
        block_k = c.physical_block_view(layer, phys0, "k")
        block_v = c.physical_block_view(layer, phys0, "v")
        assert torch.allclose(block_k, torch.full_like(block_k, 42.0 + layer * 0.01))
        assert torch.allclose(block_v, torch.full_like(block_v, 142.0 + layer * 0.01))
    # gather round-trip unchanged
    gathered = c.gather("A")
    for layer in range(c.num_layers):
        k_out, _ = gathered[layer]
        assert k_out.shape == (c.num_heads, 4, c.head_dim)
        assert torch.allclose(k_out, kv[layer][0].permute(1, 0, 2))
    assert_refcount_invariants(c)


def test_K_shapes_dtype_device_unchanged():
    c = make_cache(num_blocks=8, block_size=4, num_layers=3, num_heads=2, head_dim=5)
    d = c.describe()
    assert d["block_storage_shape"] == (8, 4, 2, 5)
    assert d["dtype"] == "torch.float32"
    assert d["device"] == "cpu"
    c.allocate("A", 1)
    # allocation/refcount did not change tensor geometry
    assert c.describe()["block_storage_shape"] == (8, 4, 2, 5)


# ── L. Block reuse ─────────────────────────────────────────────────────────────

def test_L_reuse_after_release_starts_fresh_refcount():
    c = make_cache(num_blocks=4, block_size=4)
    a = c.allocate("A", 1)
    blk = a[0]
    c.physical_block_view(0, blk, "k").fill_(7.0)
    assert c.refcount_of(blk) == 1
    c.free("A")
    assert c.refcount_of(blk) == 0  # no stale reference
    # Reuse (LIFO returns the same id)
    b = c.allocate("B", 1)
    assert b[0] == blk
    assert c.refcount_of(blk) == 1  # fresh count
    assert_refcount_invariants(c)
    # storage identity stable (metadata, not tensor realloc)
    assert c.physical_block_view(0, blk, "k").data_ptr() != 0


# ── M. Multiple sequences independent ──────────────────────────────────────────

def test_M_multiple_sequences_independent_refcounts():
    c = make_cache(num_blocks=12, block_size=4)
    c.allocate("A", 2)
    c.allocate("B", 3)
    a_blocks = set(c.blocks_for_sequence("A"))
    b_blocks = set(c.blocks_for_sequence("B"))
    assert a_blocks.isdisjoint(b_blocks)          # different physical blocks
    for b in a_blocks | b_blocks:
        assert c.refcount_of(b) == 1              # each independent, count 1
    # Freeing A must not touch B's refcounts.
    c.free("A")
    for b in a_blocks:
        assert c.refcount_of(b) == 0
    for b in b_blocks:
        assert c.refcount_of(b) == 1              # B untouched
    assert_refcount_invariants(c)
    c.free("B")
    assert c.num_free_blocks() == 12
    assert_refcount_invariants(c)


# ── refcount_of validates block id (consistent with owner_of) ──────────────────

def test_refcount_of_validates_block_id():
    c = make_cache(num_blocks=8)
    with pytest.raises(PagedKVCacheError, match="out of range"):
        c.refcount_of(8)
    with pytest.raises(PagedKVCacheError, match="out of range"):
        c.refcount_of(-1)
    with pytest.raises(PagedKVCacheError, match="must be an int"):
        c.refcount_of(True)
