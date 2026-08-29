"""Unit tests for KVCacheManager — per docs/TESTING.md §2.

Tests verify the correctness invariants from design.md §1.5:
- A page ID never appears in both free list and page table simultaneously.
- len(free_pages) + sum(len(v) for v in page_table.values()) == total_pages always.
- free() is idempotent-safe: double-free is a no-op, not a crash.
"""

import pytest

from src.kv_cache.manager import KVCacheManager


class TestKVCacheManagerAllocation:
    def test_allocate_reduces_free_list(self):
        """Allocating pages reduces the free list by exactly the requested count."""
        mgr = KVCacheManager(total_pages=100, block_size=16)
        assert mgr.num_free_pages() == 100

        mgr.allocate("seq-1", 5)
        assert mgr.num_free_pages() == 95

        mgr.allocate("seq-2", 10)
        assert mgr.num_free_pages() == 85

    def test_allocate_returns_correct_number_of_pages(self):
        """allocate() returns exactly n_pages page IDs."""
        mgr = KVCacheManager(total_pages=50, block_size=16)
        pages = mgr.allocate("seq-1", 7)
        assert len(pages) == 7
        # All page IDs should be unique
        assert len(set(pages)) == 7

    def test_allocate_appends_to_existing_sequence(self):
        """Allocating more pages for an existing sequence appends to its allocation."""
        mgr = KVCacheManager(total_pages=50, block_size=16)
        pages1 = mgr.allocate("seq-1", 3)
        pages2 = mgr.allocate("seq-1", 2)
        all_pages = mgr.pages_for_sequence("seq-1")
        assert len(all_pages) == 5
        assert all_pages == pages1 + pages2

    def test_allocate_raises_when_insufficient(self):
        """Attempting to allocate more pages than available raises ValueError."""
        mgr = KVCacheManager(total_pages=10, block_size=16)
        mgr.allocate("seq-1", 8)
        with pytest.raises(ValueError, match="Cannot allocate"):
            mgr.allocate("seq-2", 5)

    def test_free_returns_pages_to_free_list(self):
        """Freeing a sequence's pages returns all of them to the free list, exactly once.
        Double-free is a no-op, not a crash — per design.md §1.5."""
        mgr = KVCacheManager(total_pages=20, block_size=16)
        mgr.allocate("seq-1", 5)
        assert mgr.num_free_pages() == 15

        mgr.free("seq-1")
        assert mgr.num_free_pages() == 20
        # Page table should be empty for this sequence
        assert mgr.pages_for_sequence("seq-1") == []

    def test_can_allocate_false_when_insufficient(self):
        """can_allocate returns False when requested pages exceed free list size."""
        mgr = KVCacheManager(total_pages=10, block_size=16)
        mgr.allocate("seq-1", 8)
        assert mgr.can_allocate(3) is False
        assert mgr.can_allocate(2) is True

    def test_can_allocate_true_when_sufficient(self):
        """can_allocate returns True when enough pages are available."""
        mgr = KVCacheManager(total_pages=100, block_size=16)
        assert mgr.can_allocate(50) is True
        assert mgr.can_allocate(100) is True
        assert mgr.can_allocate(101) is False

    def test_double_free_is_noop(self):
        """Calling free() twice on same sequence_id does not double-free pages."""
        mgr = KVCacheManager(total_pages=20, block_size=16)
        mgr.allocate("seq-1", 5)
        mgr.free("seq-1")
        free_after_first = mgr.num_free_pages()

        # Second free should be a no-op
        mgr.free("seq-1")
        assert mgr.num_free_pages() == free_after_first

    def test_free_unknown_sequence_is_noop(self):
        """Freeing a sequence that was never allocated is a no-op."""
        mgr = KVCacheManager(total_pages=20, block_size=16)
        mgr.free("never-existed")
        assert mgr.num_free_pages() == 20

    def test_utilization(self):
        """utilization() reports correct fraction of allocated pages."""
        mgr = KVCacheManager(total_pages=100, block_size=16)
        assert mgr.utilization() == 0.0

        mgr.allocate("seq-1", 25)
        assert mgr.utilization() == 0.25

        mgr.allocate("seq-2", 25)
        assert mgr.utilization() == 0.5

        mgr.free("seq-1")
        assert mgr.utilization() == 0.25

    def test_fragmentation_estimate_removed_role_change(self):
        """Phase 4 Step 4A-pre: KVCacheManager no longer owns a physical page
        table, so the old ``fragmentation_estimate`` (which measured wasted slots
        in partially-filled physical pages) no longer belongs here. Internal
        fragmentation is a property of the PHYSICAL cache (PagedKVCache), which is
        now the single source of truth. Assert the method is gone from this thin
        delegating adapter."""
        mgr = KVCacheManager(total_pages=100, block_size=16)
        assert not hasattr(mgr, "fragmentation_estimate"), (
            "fragmentation_estimate should have moved out of the accounting adapter"
        )


class TestKVCacheManagerInvariants:
    """Phase 4 Step 4A-pre role change: KVCacheManager is a thin, tensor-free
    delegating capacity view. It owns NO independent physical free list and NO
    physical page namespace — those belong solely to PagedKVCache (the single
    source of truth). The physical uniqueness / no-overlap / conservation
    invariants are therefore tested against the REAL physical cache in
    tests/unit/test_paged_kv_physical_phase2.py, not here.

    Here we assert the NEW ownership model: the manager exposes no ``free_pages``
    / ``page_table`` internals, and its capacity queries delegate to the backing
    KVCapacityView (a count-only fallback view when no physical cache is given).
    """

    def test_no_independent_physical_free_list(self):
        """The manager must NOT resurrect an independent physical free list /
        page table. Those attributes are removed; capacity comes from the backing
        view only."""
        mgr = KVCacheManager(total_pages=20, block_size=16)
        assert not hasattr(mgr, "free_pages"), "manager must not own a physical free list"
        assert not hasattr(mgr, "page_table"), "manager must not own a physical page table"
        # It IS a tensor-free capacity view.
        from src.kv_cache.capacity import KVCapacityView
        assert isinstance(mgr, KVCapacityView)

    def test_capacity_accounting_conserved_via_backing_view(self):
        """With the count-only fallback view, admission-time accounting is
        conserved: free_blocks + recorded-allocations == total, after any
        alloc/free sequence. This models capacity semantics WITHOUT a physical
        block namespace. Property-based (hypothesis)."""
        from hypothesis import given, settings, HealthCheck
        from hypothesis import strategies as st

        @given(
            ops=st.lists(
                st.tuples(
                    st.sampled_from(["alloc", "free"]),
                    st.integers(min_value=0, max_value=9),
                    st.integers(min_value=1, max_value=5),
                ),
                min_size=10,
                max_size=50,
            )
        )
        @settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
        def check_invariant(ops):
            mgr = KVCacheManager(total_pages=50, block_size=16)
            recorded: dict[str, int] = {}
            for op_type, seq_idx, n_pages in ops:
                seq_id = f"seq-{seq_idx}"
                if op_type == "alloc":
                    if mgr.can_allocate(n_pages) and seq_id not in recorded:
                        mgr.allocate(seq_id, n_pages)
                        recorded[seq_id] = n_pages
                else:
                    mgr.free(seq_id)
                    recorded.pop(seq_id, None)
                # Conservation of the count-only accounting.
                assert mgr.free_blocks() + sum(recorded.values()) == mgr.total_pages

        check_invariant()

    def test_physical_namespace_lives_in_paged_cache(self):
        """The physical block namespace / uniqueness invariant is owned by
        PagedKVCache, not the manager. Sanity-check that a manager backed by a
        real PagedKVCache delegates capacity to it and holds no separate list."""
        import pytest as _pytest
        torch = _pytest.importorskip("torch")
        from src.kv_cache.paged_cache import PagedKVCache

        pc = PagedKVCache(num_layers=1, num_blocks=20, block_size=16,
                          num_heads=1, head_dim=4)
        mgr = KVCacheManager(total_pages=20, block_size=16, capacity=pc)
        # Manager free count == physical free count (single source of truth).
        assert mgr.free_blocks() == pc.free_blocks() == 20
        pc.allocate("seq-1", 5)
        assert mgr.free_blocks() == pc.free_blocks() == 15
        # Physical uniqueness is enforced by PagedKVCache itself.
        pc.allocate("seq-2", 3)
        a = set(pc.blocks_for_sequence("seq-1"))
        b = set(pc.blocks_for_sequence("seq-2"))
        assert a.isdisjoint(b)
