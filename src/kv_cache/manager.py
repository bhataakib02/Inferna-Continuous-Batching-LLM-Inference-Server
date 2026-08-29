"""KV-Cache Manager — a thin admission/capacity *view*, NOT an allocator.

Phase 4 Step 4A-pre (allocator reconciliation) role change
----------------------------------------------------------
Historically this class owned an INDEPENDENT integer free list
(``free_pages`` + ``page_table``) used by the Scheduler for admission
accounting. That created a SECOND allocator running in parallel with the
physical ``PagedKVCache``, and the two could drift — which becomes harmful once
prefix reuse means the number of NEW physical blocks required is smaller than
the logical requirement (see docs/phase4_allocator_reconciliation.md, approved).

Step 4A-pre removes the independent free list. There is now exactly ONE physical
free list, owned by ``PagedKVCache`` (the single physical source of truth). This
class is retained only as a thin, tensor-free **delegating adapter** that
forwards capacity questions to a backing ``KVCapacityView`` (normally the
engine's ``PagedKVCache``). It:

* owns NO physical blocks,
* owns NO free list,
* owns NO page table,
* performs NO allocation.

It exists so existing wiring/imports that reference ``KVCacheManager`` keep a
stable name while the ownership model is corrected. The final decision on whether
to retire it entirely is deferred to the later Phase 4F integration step.

For construction sites that used ``KVCacheManager(total_pages, block_size)`` to
get a standalone accounting pool WITHOUT a physical cache (e.g. some unit tests),
a backing view is optional: if none is supplied, the manager falls back to an
in-memory counter view (``_CounterCapacityView``) that models a pool of
``total_pages`` free blocks with no tensors. This keeps the *capacity semantics*
those tests rely on without resurrecting a second physical allocator in front of
``PagedKVCache`` — when a real ``PagedKVCache`` is provided (production, and the
Phase 3/4 live tests), that physical cache is the sole source of truth.
"""

from __future__ import annotations

import threading

from .capacity import KVCapacityView, ProjectedKVRequirement, compute_total_blocks


class _CounterCapacityView:
    """A tensor-free ``KVCapacityView`` backed by a simple integer counter.

    Used ONLY as a fallback when a ``KVCacheManager`` is constructed without a
    real physical ``KVCapacityView`` (e.g. isolated scheduler/admission unit
    tests that never load a model). It models a pool of ``total_blocks`` free
    blocks and tracks allocations by count — NOT by physical block id, and NOT
    with any tensor storage. It is not a physical allocator; it exists so pure
    admission-accounting tests keep meaningful capacity semantics.
    """

    def __init__(self, total_blocks: int, block_size: int) -> None:
        self.total_blocks = total_blocks
        self.block_size = block_size
        self._allocated = 0
        self._lock = threading.Lock()

    # ── KVCapacityView surface ──
    def free_blocks(self) -> int:
        with self._lock:
            return self.total_blocks - self._allocated

    def reclaimable_blocks(self) -> int:
        return 0

    def projected_new_blocks(self, prompt_token_ids: list[int]) -> ProjectedKVRequirement:
        total = compute_total_blocks(len(prompt_token_ids), self.block_size)
        return ProjectedKVRequirement.no_reuse(total)

    def can_admit(
        self,
        req: ProjectedKVRequirement,
        *,
        generation_reserve_blocks: int = 0,
    ) -> bool:
        if generation_reserve_blocks < 0:
            raise ValueError("generation_reserve_blocks must be non-negative")
        needed = req.new_blocks_required + generation_reserve_blocks
        return needed <= self.free_blocks() + self.reclaimable_blocks()

    # ── test/accounting helpers (count-only, no physical namespace) ──
    def _account_allocate(self, n_blocks: int) -> None:
        with self._lock:
            if self._allocated + n_blocks > self.total_blocks:
                raise ValueError(
                    f"Cannot allocate {n_blocks} blocks: only "
                    f"{self.total_blocks - self._allocated} available."
                )
            self._allocated += n_blocks

    def _account_free(self, n_blocks: int) -> None:
        with self._lock:
            self._allocated = max(0, self._allocated - n_blocks)


class KVCacheManager:
    """Thin, tensor-free admission/capacity view. Delegates to a
    ``KVCapacityView`` (the physical ``PagedKVCache`` in production). Owns no
    physical free list — there is exactly one, in ``PagedKVCache``.

    Construction:
        KVCacheManager(total_pages, block_size)              # fallback counter view
        KVCacheManager(total_pages, block_size, capacity=pc) # delegate to physical cache
    """

    def __init__(
        self,
        total_pages: int,
        block_size: int,
        capacity: KVCapacityView | None = None,
    ) -> None:
        self.total_pages = total_pages
        self.block_size = block_size
        # Track per-sequence block counts for the count-only fallback so that
        # legacy ``free``/``pages_for_sequence`` semantics remain meaningful in
        # isolated tests. When delegating to a real physical cache this map is
        # unused for capacity decisions (the physical cache is authoritative).
        self._seq_block_counts: dict[str, int] = {}
        self._lock = threading.Lock()

        if capacity is None:
            self._view: KVCapacityView = _CounterCapacityView(total_pages, block_size)
            self._owns_counter = True
        else:
            self._view = capacity
            self._owns_counter = False

    # ── KVCapacityView delegation (the surface the Scheduler uses) ───────────

    @property
    def view(self) -> KVCapacityView:
        """The backing tensor-free capacity view this manager delegates to."""
        return self._view

    def free_blocks(self) -> int:
        return self._view.free_blocks()

    def reclaimable_blocks(self) -> int:
        return self._view.reclaimable_blocks()

    def projected_new_blocks(self, prompt_token_ids: list[int]) -> ProjectedKVRequirement:
        return self._view.projected_new_blocks(prompt_token_ids)

    def can_admit(
        self,
        req: ProjectedKVRequirement,
        *,
        generation_reserve_blocks: int = 0,
    ) -> bool:
        return self._view.can_admit(req, generation_reserve_blocks=generation_reserve_blocks)

    # ── Backward-compatible capacity queries (delegating, no own free list) ──

    def num_free_pages(self) -> int:
        """Free blocks, from the backing view (physical cache in production)."""
        return self._view.free_blocks()

    def can_allocate(self, n_pages: int) -> bool:
        """True if ``n_pages`` NEW blocks fit in available capacity. Delegates to
        the backing view's ``can_admit`` (reserve 0), so it reflects the single
        physical free list."""
        req = ProjectedKVRequirement.no_reuse(max(0, n_pages))
        return self._view.can_admit(req)

    def utilization(self) -> float:
        """Fraction of blocks allocated (0.0-1.0), derived from the backing
        view's free count and the configured total."""
        total = self.total_pages
        if total <= 0:
            return 0.0
        free = self._view.free_blocks()
        allocated = max(0, total - free)
        return allocated / total

    # ── Count-only accounting helpers (fallback view ONLY) ───────────────────
    #
    # These NO LONGER allocate physical blocks. When backed by a real physical
    # cache they are pure no-ops for capacity (the physical cache is the sole
    # allocator, driven by the engine at prefill). When backed by the fallback
    # counter view (isolated tests), they adjust the counter so those tests keep
    # meaningful capacity semantics without a second physical allocator.

    def allocate(self, sequence_id: str, n_pages: int) -> list[int]:
        """Record an admission-time allocation of ``n_pages`` blocks.

        Returns a list of placeholder indices for API compatibility. Does NOT
        create a physical block namespace. Physical allocation happens in the
        engine/PagedKVCache at prefill.
        """
        if n_pages < 0:
            raise ValueError("n_pages must be non-negative")
        with self._lock:
            if self._owns_counter:
                # Fallback counter view: enforce capacity by count only.
                self._view._account_allocate(n_pages)  # type: ignore[attr-defined]
            prev = self._seq_block_counts.get(sequence_id, 0)
            self._seq_block_counts[sequence_id] = prev + n_pages
            # Placeholder ids (count-only). Not a physical block namespace.
            return list(range(prev, prev + n_pages))

    def free(self, sequence_id: str) -> None:
        """Release the admission-time accounting for a sequence. Idempotent.

        Physical release is performed separately via the engine's
        ``evict_kv_cache`` (``PagedKVCache.free``) through the scheduler's
        ``on_evict`` hook — unchanged.
        """
        with self._lock:
            n = self._seq_block_counts.pop(sequence_id, None)
            if n is None:
                return
            if self._owns_counter:
                self._view._account_free(n)  # type: ignore[attr-defined]

    def pages_for_sequence(self, sequence_id: str) -> list[int]:
        """Return placeholder page ids recorded for a sequence (count-only).

        For the fallback view this reflects admission accounting; for a real
        physical cache the authoritative mapping is in ``PagedKVCache`` and this
        is only the admission-side count. Returns [] for unknown sequences.
        """
        with self._lock:
            n = self._seq_block_counts.get(sequence_id, 0)
            return list(range(n))
