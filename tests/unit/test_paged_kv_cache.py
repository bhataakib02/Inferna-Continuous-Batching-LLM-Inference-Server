"""Unit tests for the physical PagedKVCache (src/kv_cache/paged_cache.py).

These verify genuine physical block management: allocation, release, reuse,
exhaustion, partial final blocks, bounds checking, double-free safety,
use-after-free protection, no leaks, and KV tensor round-trip fidelity.
No model is required — the cache stores arbitrary K/V tensors.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.kv_cache.paged_cache import PagedKVCache, PagedKVCacheError


def make_cache(num_blocks=8, block_size=4, num_layers=2, num_heads=3, head_dim=5):
    return PagedKVCache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
    )


def new_kv(cache, num_tokens):
    """Build per-layer (k, v) new-token tensors shaped (num_tokens, heads, dim)."""
    return [
        (
            torch.randn(num_tokens, cache.num_heads, cache.head_dim),
            torch.randn(num_tokens, cache.num_heads, cache.head_dim),
        )
        for _ in range(cache.num_layers)
    ]


# ── Allocation / accounting ──────────────────────────────────────────────────

def test_allocate_reduces_free_blocks():
    c = make_cache(num_blocks=8)
    assert c.num_free_blocks() == 8
    c.allocate("s1", 3)
    assert c.num_free_blocks() == 5
    assert len(c.blocks_for_sequence("s1")) == 3


def test_allocate_appends_on_growth():
    c = make_cache(num_blocks=8)
    a = c.allocate("s1", 2)
    b = c.allocate("s1", 1)
    assert c.blocks_for_sequence("s1") == a + b


def test_exhaustion_raises():
    c = make_cache(num_blocks=4)
    c.allocate("s1", 4)
    assert c.can_allocate(1) is False
    with pytest.raises(PagedKVCacheError, match="Cannot allocate"):
        c.allocate("s2", 1)


def test_conservation_invariant():
    c = make_cache(num_blocks=10)
    c.allocate("a", 3)
    c.allocate("b", 2)
    in_tables = sum(len(c.blocks_for_sequence(s)) for s in ("a", "b"))
    assert c.num_free_blocks() + in_tables == c.num_blocks


def test_no_block_in_free_and_table():
    c = make_cache(num_blocks=10)
    c.allocate("a", 3)
    c.allocate("b", 4)
    free = set(c._free_blocks)
    for s in ("a", "b"):
        for blk in c.blocks_for_sequence(s):
            assert blk not in free


# ── Release / reuse / double-free ─────────────────────────────────────────────

def test_free_returns_blocks():
    c = make_cache(num_blocks=8)
    c.allocate("s1", 5)
    c.free("s1")
    assert c.num_free_blocks() == 8
    assert c.blocks_for_sequence("s1") == []


def test_double_free_is_noop():
    c = make_cache(num_blocks=8)
    c.allocate("s1", 3)
    c.free("s1")
    after = c.num_free_blocks()
    c.free("s1")  # must not crash or over-return
    assert c.num_free_blocks() == after


def test_free_unknown_is_noop():
    c = make_cache(num_blocks=8)
    c.free("never")
    assert c.num_free_blocks() == 8


def test_reuse_after_free():
    c = make_cache(num_blocks=4)
    c.allocate("s1", 4)
    c.free("s1")
    # All blocks should be reusable by a new sequence.
    blks = c.allocate("s2", 4)
    assert len(blks) == 4
    assert c.num_free_blocks() == 0


# ── Physical write / read round-trip ──────────────────────────────────────────

def test_append_and_gather_roundtrip():
    c = make_cache(num_blocks=8, block_size=4)
    c.allocate("s1", 0)
    kv = new_kv(c, 6)  # 6 tokens -> needs 2 blocks (block_size 4)
    c.append("s1", kv)
    assert c.sequence_length("s1") == 6
    assert len(c.blocks_for_sequence("s1")) == 2  # ceil(6/4)

    gathered = c.gather("s1")
    assert len(gathered) == c.num_layers
    for layer in range(c.num_layers):
        k_in, v_in = kv[layer]              # (6, heads, dim)
        k_out, v_out = gathered[layer]      # (heads, 6, dim)
        assert torch.allclose(k_out, k_in.permute(1, 0, 2))
        assert torch.allclose(v_out, v_in.permute(1, 0, 2))


def test_incremental_append_grows_blocks():
    c = make_cache(num_blocks=8, block_size=4)
    c.allocate("s1", 0)
    c.append("s1", new_kv(c, 3))   # 1 block, partial (3/4 filled)
    assert len(c.blocks_for_sequence("s1")) == 1
    c.append("s1", new_kv(c, 3))   # now 6 tokens -> 2 blocks
    assert c.sequence_length("s1") == 6
    assert len(c.blocks_for_sequence("s1")) == 2


def test_partial_final_block_gather_length():
    c = make_cache(num_blocks=8, block_size=4)
    c.allocate("s1", 0)
    c.append("s1", new_kv(c, 5))  # 5 tokens -> 2 blocks, last block partial
    k_out, _ = c.gather("s1")[0]
    assert k_out.shape[1] == 5  # only real tokens, not padded to 8


# ── Bounds / use-after-free ───────────────────────────────────────────────────

def test_append_after_free_raises():
    c = make_cache(num_blocks=8)
    c.allocate("s1", 0)
    c.append("s1", new_kv(c, 2))
    c.free("s1")
    with pytest.raises(PagedKVCacheError, match="no allocation"):
        c.append("s1", new_kv(c, 1))


def test_gather_after_free_raises():
    c = make_cache(num_blocks=8)
    c.allocate("s1", 0)
    c.append("s1", new_kv(c, 2))
    c.free("s1")
    with pytest.raises(PagedKVCacheError, match="no allocation"):
        c.gather("s1")


def test_append_wrong_layer_count_raises():
    c = make_cache(num_blocks=8, num_layers=2)
    c.allocate("s1", 0)
    bad = [(torch.randn(1, c.num_heads, c.head_dim), torch.randn(1, c.num_heads, c.head_dim))]
    with pytest.raises(PagedKVCacheError, match="expected .* layers"):
        c.append("s1", bad)


def test_append_exhaustion_raises():
    c = make_cache(num_blocks=2, block_size=4)
    c.allocate("s1", 0)
    with pytest.raises(PagedKVCacheError):
        c.append("s1", new_kv(c, 12))  # needs 3 blocks, only 2 exist


def test_no_leak_across_lifecycle():
    c = make_cache(num_blocks=6, block_size=4)
    for i in range(20):
        sid = f"s{i}"
        c.allocate(sid, 0)
        c.append(sid, new_kv(c, 5))
        c.free(sid)
    assert c.num_free_blocks() == c.num_blocks


def test_two_sequences_isolated():
    c = make_cache(num_blocks=8, block_size=4)
    c.allocate("a", 0)
    c.allocate("b", 0)
    ka = new_kv(c, 2)
    kb = new_kv(c, 2)
    c.append("a", ka)
    c.append("b", kb)
    ga = c.gather("a")[0][0]
    gb = c.gather("b")[0][0]
    assert torch.allclose(ga, ka[0][0].permute(1, 0, 2))
    assert torch.allclose(gb, kb[0][0].permute(1, 0, 2))
    assert not torch.allclose(ga, gb)


def test_utilization_tracks_allocation():
    c = make_cache(num_blocks=10)
    assert c.utilization() == 0.0
    c.allocate("s1", 5)
    assert c.utilization() == 0.5
    c.free("s1")
    assert c.utilization() == 0.0


def test_reset_releases_all():
    c = make_cache(num_blocks=8)
    c.allocate("a", 3)
    c.allocate("b", 2)
    c.reset()
    assert c.num_free_blocks() == 8
    assert not c.has_sequence("a")
