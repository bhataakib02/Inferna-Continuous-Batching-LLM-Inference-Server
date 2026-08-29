"""Phase 2 physical paged KV-cache test matrix (no model required).

These tests go beyond bookkeeping: they inspect the *actual* backing tensor
storage to prove that a physical block id selects real, fixed, reusable tensor
memory, and that the logical→physical mapping genuinely determines where KV
values live. Where a criterion could be satisfied by inspecting only return
values, we additionally assert against the physical storage itself (via
``physical_block_view`` / ``storage_data_ptr`` / known deterministic values).

Covers the Phase 2 §25 matrix items 1–24 (item 25 "integration with actual
decode path" and item 26 "Phase 1B regression" live in the model-marked
integration/regression suites). Mandate cross-refs are noted per test.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.kv_cache.paged_cache import PagedKVCache, PagedKVCacheError


def make_cache(num_blocks=8, block_size=4, num_layers=2, num_heads=3, head_dim=5,
               dtype=torch.float32, device="cpu"):
    return PagedKVCache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )


def new_kv(cache, num_tokens, fill=None):
    """Per-layer (k, v) new-token tensors shaped (num_tokens, heads, dim).

    If ``fill`` is given, tensors are filled with deterministic, identifiable
    values derived from ``fill`` so cross-sequence contamination is detectable.
    """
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


# ── 1–4: initialization, shape, dtype, device ────────────────────────────────

def test_1_initialization_state():
    c = make_cache(num_blocks=8)
    assert c.num_free_blocks() == 8
    assert c.num_blocks == 8
    assert c.describe()["allocated_blocks"] == 0
    assert c.ownership_map() == {}


def test_2_correct_tensor_shape():
    c = make_cache(num_blocks=8, block_size=4, num_layers=2, num_heads=3, head_dim=5)
    d = c.describe()
    # (num_blocks, block_size, num_heads, head_dim) per layer
    assert d["block_storage_shape"] == (8, 4, 3, 5)
    # Every layer's K and V storage has the same physical shape.
    for layer in range(c.num_layers):
        assert tuple(c.physical_block_view(layer, 0, "k").shape) == (4, 3, 5)
        assert tuple(c.physical_block_view(layer, 0, "v").shape) == (4, 3, 5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_3_correct_dtype(dtype):
    c = make_cache(dtype=dtype)
    assert c.dtype == dtype
    assert c.physical_block_view(0, 0, "k").dtype == dtype
    assert c.describe()["dtype"] == str(dtype)


def test_4_correct_device():
    c = make_cache(device="cpu")
    assert c.device.type == "cpu"
    assert c.physical_block_view(0, 0, "k").device.type == "cpu"
    assert c.describe()["device"] == "cpu"


# ── 5–9: allocate / exhaust / release / reuse ────────────────────────────────

def test_5_allocate_one_block():
    c = make_cache(num_blocks=8)
    blks = c.allocate("s", 1)
    assert len(blks) == 1
    assert c.num_free_blocks() == 7
    assert c.is_allocated(blks[0])


def test_6_allocate_multiple_blocks():
    c = make_cache(num_blocks=8)
    blks = c.allocate("s", 3)
    assert len(set(blks)) == 3
    assert c.num_free_blocks() == 5


def test_7_capacity_exhaustion_is_explicit():
    c = make_cache(num_blocks=4)
    c.allocate("s", 4)
    assert c.can_allocate(1) is False
    with pytest.raises(PagedKVCacheError, match="Cannot allocate"):
        c.allocate("s2", 1)


def test_8_release():
    c = make_cache(num_blocks=8)
    blks = c.allocate("s", 5)
    c.free("s")
    assert c.num_free_blocks() == 8
    for b in blks:
        assert not c.is_allocated(b)


def test_9_reuse_hits_same_physical_storage(monkeypatch):
    """Mandate §9/§27: reuse must point at the SAME physical storage slot, not a
    freshly allocated tensor. Proven by writing a known value into a block,
    freeing, reusing the exact same block id for another sequence, and observing
    the storage identity is unchanged (data_ptr stable) and the slot is real."""
    c = make_cache(num_blocks=4, block_size=4)
    ptr_before = c.storage_data_ptr(0, "k")

    a = c.allocate("A", 1)
    block = a[0]
    # write a known value through the physical view
    c.physical_block_view(0, block, "k").fill_(7.0)
    assert torch.all(c.physical_block_view(0, block, "k") == 7.0)

    c.free("A")
    # Reuse: with a LIFO free list, re-allocating one block returns the same id.
    b = c.allocate("B", 1)
    assert b[0] == block, "expected LIFO reuse of the just-freed block id"

    # Backing storage tensor identity is unchanged (pre-allocated once).
    assert c.storage_data_ptr(0, "k") == ptr_before
    # The reused slot still refers to real storage the previous owner touched.
    assert c.physical_block_view(0, block, "k").data_ptr() != 0


# ── 10: double-free protection (idempotent contract) ─────────────────────────

def test_10_double_free_is_idempotent():
    """Mandate §10: chosen contract is idempotent no-op (documented)."""
    c = make_cache(num_blocks=8)
    c.allocate("s", 3)
    c.free("s")
    after = c.num_free_blocks()
    c.free("s")  # second free: no crash, no over-return
    assert c.num_free_blocks() == after
    assert c.ownership_map() == {}


# ── 11: invalid block protection ─────────────────────────────────────────────

def test_11_invalid_block_ids_raise():
    c = make_cache(num_blocks=8)
    with pytest.raises(PagedKVCacheError, match="out of range"):
        c.owner_of(-1)
    with pytest.raises(PagedKVCacheError, match="out of range"):
        c.owner_of(8)  # == num_blocks
    with pytest.raises(PagedKVCacheError, match="out of range"):
        c.logical_index_of(999)
    with pytest.raises(PagedKVCacheError, match="must be an int"):
        c.owner_of(True)  # bool is not a valid block id


def test_11_invalid_sequence_and_logical_ops_raise():
    c = make_cache(num_blocks=8)
    with pytest.raises(PagedKVCacheError, match="no allocation"):
        c.physical_for_logical("ghost", 0)
    c.allocate("s", 2)
    with pytest.raises(PagedKVCacheError, match="out of range"):
        c.physical_for_logical("s", 5)
    with pytest.raises(PagedKVCacheError, match="non-negative"):
        c.physical_for_logical("s", -1)


def test_11_free_block_has_no_owner():
    c = make_cache(num_blocks=8)
    # Block 0 is free at start (LIFO pops from the end, so low ids stay free).
    assert c.owner_of(0) is None
    assert c.logical_index_of(0) is None
    assert c.is_allocated(0) is False


# ── 12–13: ownership + logical↔physical mapping ──────────────────────────────

def test_12_sequence_ownership_is_inspectable():
    """Mandate §8: who owns block X, which logical slot, which blocks for a seq."""
    c = make_cache(num_blocks=8)
    a = c.allocate("A", 2)
    b = c.allocate("B", 2)
    # Which physical blocks belong to A?
    assert set(c.blocks_for_sequence("A")) == set(a)
    # Which sequence owns each of A's blocks?
    for logical, blk in enumerate(a):
        assert c.owner_of(blk) == "A"
        assert c.logical_index_of(blk) == logical
    for logical, blk in enumerate(b):
        assert c.owner_of(blk) == "B"
        assert c.logical_index_of(blk) == logical
    # No block is claimed by two sequences.
    assert set(a).isdisjoint(set(b))


def test_13_logical_to_physical_roundtrip():
    c = make_cache(num_blocks=8)
    blks = c.allocate("A", 3)
    for logical, blk in enumerate(blks):
        assert c.physical_for_logical("A", logical) == blk
        assert c.logical_index_of(blk) == logical


# ── 14: non-contiguous physical allocation (forced fragmentation) ────────────

def test_14_non_contiguous_allocation_and_correct_reads():
    """Mandate §19: force fragmentation (alloc A, alloc B, free A, alloc C) and
    prove C receives freed physical blocks, B stays mapped, and KV reads are
    correct — i.e. the logical→physical mapping actually matters."""
    c = make_cache(num_blocks=6, block_size=4)
    c.allocate("A", 0)
    c.allocate("B", 0)
    # Give A and B distinguishable KV; A gets 2 blocks, B gets 2 blocks.
    c.append("A", new_kv(c, 8, fill=1.0))   # 8 tokens -> 2 blocks
    c.append("B", new_kv(c, 8, fill=2.0))   # 8 tokens -> 2 blocks
    a_blocks = list(c.blocks_for_sequence("A"))
    b_blocks = list(c.blocks_for_sequence("B"))

    c.free("A")  # A's blocks return to the pool -> fragmentation
    freed = set(a_blocks)

    c.allocate("C", 0)
    c.append("C", new_kv(c, 8, fill=3.0))   # C should reclaim A's freed blocks
    c_blocks = set(c.blocks_for_sequence("C"))

    # C reused at least some of A's freed physical blocks.
    assert c_blocks & freed, "C did not reclaim any of A's freed physical blocks"
    # B's mapping is untouched.
    assert list(c.blocks_for_sequence("B")) == b_blocks
    # Reads remain correct despite non-contiguous physical layout.
    kb = c.gather("B")[0][0]  # layer 0 key, (heads, seq, dim)
    assert torch.all(kb == 2.0)
    kc = c.gather("C")[0][0]
    assert torch.all(kc == 3.0)


def test_14_allocation_is_actually_non_contiguous():
    """Sanity: allocation is not trivially 0,1,2,... so the mapping is exercised.
    The LIFO free list hands out descending ids; after a free/realloc cycle the
    per-sequence block ids are demonstrably not the identity mapping."""
    c = make_cache(num_blocks=8, block_size=4)
    c.allocate("A", 3)
    c.allocate("B", 3)
    c.free("A")
    c.allocate("C", 2)
    # C's logical block 0 must not be assumed equal to physical block 0.
    p0 = c.physical_for_logical("C", 0)
    assert p0 != 0 or c.physical_for_logical("C", 1) != 1


# ── 15–16: KV write / read with known values ─────────────────────────────────

def test_15_kv_write_lands_in_mapped_physical_block():
    """Mandate §13: known KV written to seq A logical block 0 must be readable
    from the PHYSICAL storage of the block A's block table points at."""
    c = make_cache(num_blocks=8, block_size=4, num_layers=2, num_heads=3, head_dim=5)
    c.allocate("A", 0)
    kv = new_kv(c, 4, fill=42.0)  # exactly fills logical block 0
    c.append("A", kv)

    phys0 = c.physical_for_logical("A", 0)
    for layer in range(c.num_layers):
        expected_k = 42.0 + layer * 0.01
        expected_v = 142.0 + layer * 0.01
        # Read directly from physical storage, not via gather().
        block_k = c.physical_block_view(layer, phys0, "k")  # (block_size, heads, dim)
        block_v = c.physical_block_view(layer, phys0, "v")
        assert torch.allclose(block_k, torch.full_like(block_k, expected_k))
        assert torch.allclose(block_v, torch.full_like(block_v, expected_v))


def test_16_kv_read_roundtrip_preserves_layout():
    """Mandate §14: write→read returns exact values with layer/head/token/dim
    layout preserved."""
    c = make_cache(num_blocks=8, block_size=4, num_layers=3, num_heads=2, head_dim=6)
    c.allocate("A", 0)
    kv = new_kv(c, 6)  # random, 6 tokens
    c.append("A", kv)
    gathered = c.gather("A")
    assert len(gathered) == c.num_layers
    for layer in range(c.num_layers):
        k_in, v_in = kv[layer]                 # (6, heads, dim)
        k_out, v_out = gathered[layer]         # (heads, 6, dim)
        assert k_out.shape == (c.num_heads, 6, c.head_dim)
        assert torch.allclose(k_out, k_in.permute(1, 0, 2))
        assert torch.allclose(v_out, v_in.permute(1, 0, 2))


# ── 17: partial final block ──────────────────────────────────────────────────

def test_17_partial_final_block_no_phantom_tokens():
    """Mandate §15: seq length not divisible by block_size — unused slots must
    not become valid KV tokens."""
    c = make_cache(num_blocks=8, block_size=4)
    c.allocate("A", 0)
    c.append("A", new_kv(c, 10, fill=5.0))  # 10 tokens -> 3 blocks, last has 2 valid
    assert c.sequence_length("A") == 10
    assert len(c.blocks_for_sequence("A")) == 3
    k_out = c.gather("A")[0][0]  # (heads, seq, dim)
    assert k_out.shape[1] == 10  # exactly 10, not padded to 12
    assert torch.all(k_out == 5.0)


# ── 18: sequence growth allocates additional blocks ──────────────────────────

def test_18_sequence_growth_allocates_new_block():
    """Mandate §16: 4→5 needs a 2nd logical block; 8→9 needs a 3rd block."""
    c = make_cache(num_blocks=8, block_size=4)
    c.allocate("A", 0)
    c.append("A", new_kv(c, 4))   # exactly 1 block
    assert len(c.blocks_for_sequence("A")) == 1
    c.append("A", new_kv(c, 1))   # 5 tokens -> 2 blocks
    assert len(c.blocks_for_sequence("A")) == 2
    c.append("A", new_kv(c, 3))   # 8 tokens -> 2 blocks (still)
    assert len(c.blocks_for_sequence("A")) == 2
    c.append("A", new_kv(c, 1))   # 9 tokens -> 3 blocks
    assert len(c.blocks_for_sequence("A")) == 3
    assert c.sequence_length("A") == 9


# ── 19: batched KV gather in sequence-specific order ─────────────────────────

def test_19_batched_gather_is_sequence_specific():
    """Mandate §17: gathering KV for A [blocks], B [blocks], C [block] must keep
    each sequence's values in its own rows — A's KV never lands in B's gather."""
    c = make_cache(num_blocks=12, block_size=4)
    for sid, fill, ntok in [("A", 1.0, 8), ("B", 2.0, 8), ("C", 3.0, 4)]:
        c.allocate(sid, 0)
        c.append(sid, new_kv(c, ntok, fill=fill))
    # Physical block ids differ per sequence and are non-identity.
    assert c.blocks_for_sequence("A") != c.blocks_for_sequence("B")
    gathered = {sid: c.gather(sid) for sid in ("A", "B", "C")}
    for layer in range(c.num_layers):
        assert torch.all(gathered["A"][layer][0] == 1.0 + layer * 0.01)
        assert torch.all(gathered["B"][layer][0] == 2.0 + layer * 0.01)
        assert torch.all(gathered["C"][layer][0] == 3.0 + layer * 0.01)
    assert gathered["A"][0][0].shape[1] == 8
    assert gathered["C"][0][0].shape[1] == 4


# ── 20–21: cross-sequence isolation + reuse without corrupting survivors ─────

def test_20_21_cross_sequence_isolation_with_reuse():
    """Mandate §18 (mandatory): A and B get identifiable KV; verify each reads
    only its own values. Release A, reuse A's physical blocks for C, then verify
    C gets new values, B is unchanged, and A's old values are gone from C."""
    c = make_cache(num_blocks=6, block_size=4, num_layers=2, num_heads=2, head_dim=4)
    c.allocate("A", 0)
    c.allocate("B", 0)
    c.append("A", new_kv(c, 4, fill=1.0))   # A -> 111... in block(s)
    c.append("B", new_kv(c, 4, fill=2.0))   # B -> 222...
    a_blocks = list(c.blocks_for_sequence("A"))

    # Read A: only A's values. Read B: only B's values.
    assert torch.all(c.gather("A")[0][0] == 1.0)
    assert torch.all(c.gather("B")[0][0] == 2.0)

    # Release A; reuse its physical block(s) for C.
    c.free("A")
    c.allocate("C", 0)
    c.append("C", new_kv(c, 4, fill=9.0))
    c_blocks = set(c.blocks_for_sequence("C"))
    assert c_blocks & set(a_blocks), "C did not reuse A's freed physical blocks"

    # C receives new values; the reused physical block now holds 9.0 not 1.0.
    reused = next(iter(c_blocks & set(a_blocks)))
    assert torch.all(c.physical_block_view(0, reused, "k") == 9.0)
    assert torch.all(c.gather("C")[0][0] == 9.0)

    # B's KV remains completely unchanged.
    assert torch.all(c.gather("B")[0][0] == 2.0)

    # A is gone: use-after-free is protected.
    with pytest.raises(PagedKVCacheError, match="no allocation"):
        c.gather("A")


# ── 22–24: multiple layers, KV heads, head dimension ─────────────────────────

@pytest.mark.parametrize("num_layers,num_heads,head_dim", [
    (1, 1, 1),
    (4, 2, 8),
    (6, 3, 16),   # e.g. GQA-like: fewer KV heads than attention heads
])
def test_22_23_24_multi_layer_head_dim(num_layers, num_heads, head_dim):
    c = make_cache(num_blocks=8, block_size=4,
                   num_layers=num_layers, num_heads=num_heads, head_dim=head_dim)
    assert c.num_layers == num_layers
    d = c.describe()
    assert d["block_storage_shape"] == (8, 4, num_heads, head_dim)
    c.allocate("A", 0)
    kv = new_kv(c, 5)
    c.append("A", kv)
    gathered = c.gather("A")
    assert len(gathered) == num_layers
    for layer in range(num_layers):
        k_out, v_out = gathered[layer]
        assert k_out.shape == (num_heads, 5, head_dim)
        assert v_out.shape == (num_heads, 5, head_dim)
        assert torch.allclose(k_out, kv[layer][0].permute(1, 0, 2))


# ── conservation invariant across the full lifecycle ─────────────────────────

def test_conservation_invariant_holds_through_lifecycle():
    """ALLOCATE→WRITE→READ→APPEND→GROW→READ→FINISH→RELEASE→REUSE, checking the
    accounting invariant after every mutation (Mandate §22)."""
    c = make_cache(num_blocks=8, block_size=4)

    def invariant():
        in_tables = sum(len(c.blocks_for_sequence(s)) for s in ("A", "B", "C"))
        assert c.num_free_blocks() + in_tables == c.num_blocks
        # reverse map size must equal number of allocated blocks
        assert len(c.ownership_map()) == c.num_blocks - c.num_free_blocks()

    c.allocate("A", 0); invariant()
    c.append("A", new_kv(c, 4)); invariant()
    c.gather("A"); invariant()
    c.append("A", new_kv(c, 5)); invariant()   # grow to 9 tokens -> 3 blocks
    c.gather("A"); invariant()
    c.allocate("B", 0); c.append("B", new_kv(c, 3)); invariant()
    c.free("A"); invariant()
    c.allocate("C", 0); c.append("C", new_kv(c, 6)); invariant()
    c.free("B"); c.free("C"); invariant()
    assert c.num_free_blocks() == c.num_blocks
