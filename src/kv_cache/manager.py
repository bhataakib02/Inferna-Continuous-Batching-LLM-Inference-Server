"""KV-Cache Manager — paged memory management for KV-cache tensors.

Implements design.md §1.4: a page table mapping sequence IDs to allocated
page IDs, a free list for O(1) allocation, and correctness invariants
enforced by unit tests (design.md §1.5).
"""

from __future__ import annotations

import threading


class KVCacheManager:
    """Manages paged KV-cache allocation for active sequences.

    Correctness invariants (enforced by unit tests per design.md §1.5):
    - A page ID is never present in both the free list and any sequence's
      page-table entry simultaneously.
    - len(free_pages) + sum(len(v) for v in page_table.values()) == total_pages
    - free() is idempotent-safe: double-free is a no-op, not a crash.
    """

    def __init__(self, total_pages: int, block_size: int) -> None:
        """Initialize the KV-Cache Manager.

        Args:
            total_pages: Total number of pages in the cache pool.
            block_size: Number of tokens per page.
        """
        self.total_pages = total_pages
        self.block_size = block_size
        self.free_pages: list[int] = list(range(total_pages))
        self.page_table: dict[str, list[int]] = {}
        self._lock = threading.Lock()

    def can_allocate(self, n_pages: int) -> bool:
        """Returns True if n_pages can be allocated from the free list.

        Args:
            n_pages: Number of pages requested.

        Returns:
            True if sufficient pages are available, False otherwise.
        """
        with self._lock:
            return len(self.free_pages) >= n_pages

    def allocate(self, sequence_id: str, n_pages: int) -> list[int]:
        """Allocates n_pages for the given sequence_id.

        Pops page IDs from the free list and assigns them to the sequence
        in the page table. If the sequence already has pages, appends to
        the existing allocation (growing the sequence's KV storage).

        Args:
            sequence_id: Unique identifier for the sequence.
            n_pages: Number of pages to allocate.

        Returns:
            List of allocated page IDs.

        Raises:
            ValueError: If not enough pages are available.
        """
        with self._lock:
            if len(self.free_pages) < n_pages:
                raise ValueError(
                    f"Cannot allocate {n_pages} pages: only {len(self.free_pages)} available."
                )

            allocated: list[int] = []
            for _ in range(n_pages):
                page_id = self.free_pages.pop()
                allocated.append(page_id)

            if sequence_id not in self.page_table:
                self.page_table[sequence_id] = []
            self.page_table[sequence_id].extend(allocated)

            return allocated

    def free(self, sequence_id: str) -> None:
        """Frees all pages belonging to sequence_id.

        Returns all page IDs owned by the sequence to the free list.
        Idempotent: calling free() on an already-freed or unknown
        sequence_id is a no-op (per design.md §1.5).

        Args:
            sequence_id: Unique identifier for the sequence to free.
        """
        with self._lock:
            if sequence_id not in self.page_table:
                return  # Idempotent: no-op on unknown/already-freed sequence

            pages = self.page_table.pop(sequence_id)
            self.free_pages.extend(pages)

    def utilization(self) -> float:
        """Returns fraction of total_pages currently allocated (0.0-1.0)."""
        with self._lock:
            allocated = self.total_pages - len(self.free_pages)
            return allocated / self.total_pages if self.total_pages > 0 else 0.0

    def fragmentation_estimate(self) -> float:
        """Returns estimated internal fragmentation: wasted slots in
        partially-filled last pages across all active sequences, as a
        fraction of total allocated capacity.

        Internal fragmentation occurs when the last page of a sequence
        is only partially filled. This reports the waste ratio.
        """
        with self._lock:
            if not self.page_table:
                return 0.0

            total_allocated_slots = 0
            total_wasted_slots = 0

            for pages in self.page_table.values():
                n_pages = len(pages)
                if n_pages > 0:
                    total_allocated_slots += n_pages * self.block_size
                    # Assume on average the last page is half-full
                    # (conservative estimate; exact value requires tracking
                    # actual token count per sequence, added in Phase 3)
                    total_wasted_slots += self.block_size // 2

            if total_allocated_slots == 0:
                return 0.0
            return total_wasted_slots / total_allocated_slots

    def num_free_pages(self) -> int:
        """Returns the current number of free pages."""
        with self._lock:
            return len(self.free_pages)

    def pages_for_sequence(self, sequence_id: str) -> list[int]:
        """Returns the list of page IDs allocated to a sequence."""
        with self._lock:
            return list(self.page_table.get(sequence_id, []))
