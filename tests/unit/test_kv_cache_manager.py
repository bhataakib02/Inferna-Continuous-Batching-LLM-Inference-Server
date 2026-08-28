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

    def test_fragmentation_estimate(self):
        """fragmentation_estimate() returns a value between 0 and 1."""
        mgr = KVCacheManager(total_pages=100, block_size=16)
        assert mgr.fragmentation_estimate() == 0.0

        mgr.allocate("seq-1", 10)
        frag = mgr.fragmentation_estimate()
        assert 0.0 <= frag <= 1.0


class TestKVCacheManagerInvariants:
    def test_page_conservation_invariant(self):
        """After any sequence of random alloc/free operations,
        len(free_pages) + sum(len(v) for v in page_table.values()) == total_pages.
        Property-based test using hypothesis."""
        from hypothesis import given, settings, HealthCheck
        from hypothesis import strategies as st

        @given(
            ops=st.lists(
                st.tuples(
                    st.sampled_from(["alloc", "free"]),
                    st.integers(min_value=0, max_value=9),  # sequence index
                    st.integers(min_value=1, max_value=5),  # pages to alloc
                ),
                min_size=10,
                max_size=50,
            )
        )
        @settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
        def check_invariant(ops):
            mgr = KVCacheManager(total_pages=50, block_size=16)

            for op_type, seq_idx, n_pages in ops:
                seq_id = f"seq-{seq_idx}"
                if op_type == "alloc":
                    if mgr.can_allocate(n_pages):
                        mgr.allocate(seq_id, n_pages)
                else:
                    mgr.free(seq_id)

                # Invariant must hold after every operation
                total_in_table = sum(len(v) for v in mgr.page_table.values())
                assert len(mgr.free_pages) + total_in_table == mgr.total_pages

        check_invariant()

    def test_no_page_in_both_free_and_table(self):
        """A page ID is never in both the free list and any page-table entry."""
        mgr = KVCacheManager(total_pages=20, block_size=16)

        mgr.allocate("seq-1", 5)
        mgr.allocate("seq-2", 3)

        # Check: no overlap between free list and allocated pages
        free_set = set(mgr.free_pages)
        for pages in mgr.page_table.values():
            for page_id in pages:
                assert page_id not in free_set

        # After freeing, pages return to free list
        mgr.free("seq-1")
        free_set = set(mgr.free_pages)
        for pages in mgr.page_table.values():
            for page_id in pages:
                assert page_id not in free_set

    def test_allocated_pages_are_unique_across_sequences(self):
        """No two sequences share the same page ID."""
        mgr = KVCacheManager(total_pages=50, block_size=16)

        mgr.allocate("seq-1", 5)
        mgr.allocate("seq-2", 5)
        mgr.allocate("seq-3", 5)

        all_pages: list[int] = []
        for pages in mgr.page_table.values():
            all_pages.extend(pages)

        assert len(all_pages) == len(set(all_pages))
