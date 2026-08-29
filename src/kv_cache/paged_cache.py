"""Physical paged KV cache — real tensor storage mapped through a block table.

This module implements a *genuine* paged KV cache: it owns pre-allocated
physical K/V tensor storage and maps each sequence's logical token positions
to physical block slots. Writing a sequence's KV state copies real tensor data
into the physical blocks it owns; reading reconstructs a per-sequence
contiguous view (a transformers ``DynamicCache``) by gathering from those
physical blocks so the stock Hugging Face attention can consume it.

Design and its HONEST limitation
--------------------------------
vLLM-style PagedAttention performs attention *directly* over non-contiguous
physical blocks inside a custom CUDA kernel. Stock Hugging Face models do NOT
expose a block-table hook into their attention; they expect a contiguous
per-layer ``(batch, heads, seq, head_dim)`` tensor. Rewriting every model's
attention kernel is out of scope and would be model-specific.

Therefore this implementation:

* stores KV in real, bounded, pre-allocated physical blocks,
* allocates / frees / reuses those blocks with strict accounting,
* enforces bounds, double-free and use-after-free protection,
* and, at model-execution time, *gathers* the physical blocks belonging to a
  sequence into a contiguous tensor view to feed HF attention.

This is a real physical paging layer with a contiguous-gather bridge to the
model. It is NOT in-kernel paged attention. Do not describe it as full
vLLM PagedAttention. See docs/architecture.md §"KV cache" for the exact
limitation.

On ``src/kv_cache/page.py`` (Phase 2 §24 decision)
--------------------------------------------------
There is deliberately NO ``page.py`` module with a per-block ``Page`` /
``PhysicalBlock`` object. The physical block pool is represented as dense
per-layer tensors of shape ``(num_blocks, block_size, num_heads, head_dim)``
plus integer block tables and an integer reverse-ownership map. A physical
block id is simply an index into the first dimension of those tensors. This is
the standard block-pool representation (the same shape vLLM uses for its KV
blocks) and it keeps allocation/lookup O(1) with no per-token Python object
overhead. Wrapping each block in a ``Page`` object would add allocation cost
and a second place for state to drift out of sync with the tensors, i.e. a dead
abstraction. Ownership/introspection that a ``Page`` object might have carried
(owner, logical index, block view) is instead provided by explicit methods on
this class: ``owner_of``, ``logical_index_of``, ``physical_for_logical``,
``ownership_map``, and ``physical_block_view``. Hence ``page.py`` is
intentionally absent.
"""

from __future__ import annotations

import threading

import torch

from .capacity import ProjectedKVRequirement, compute_total_blocks

from collections import OrderedDict
from dataclasses import dataclass


class PagedKVCacheError(RuntimeError):
    """Raised on KV-cache misuse: bounds violation, use-after-free, exhaustion."""


@dataclass(frozen=True)
class _PrefixEntry:
    """One entry in the Phase 4C prefix index (metadata only).

    Maps a deterministic chained block-hash key to a physical block, plus the
    block's token ids for collision validation and the parent hash for the
    chain. Holds NO K/V tensors — PagedKVCache remains the physical owner.
    """

    block_hash: str
    physical_block_id: int
    block_index: int
    parent_hash: str
    token_ids: tuple[int, ...]


class PagedKVCache:
    """Owns physical K/V block storage and per-sequence block tables.

    Physical storage layout (per layer, for K and V separately)::

        tensor shape = (num_blocks, block_size, num_heads, head_dim)

    A *block* holds ``block_size`` token slots. Each sequence owns an ordered
    list of physical block ids (its block table). Logical token position ``t``
    of a sequence lives in::

        block_table[t // block_size] , slot (t % block_size)

    Correctness invariants (enforced by unit tests):
    - A block id is never in both the free list and any block table.
    - len(free_blocks) + sum(len(table) for table in block_tables.values())
      == num_blocks, always.
    - free() is idempotent: freeing an unknown/already-freed sequence is a no-op.
    - Writing or reading beyond a sequence's allocated capacity raises
      PagedKVCacheError (no silent out-of-bounds access).
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")

        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        # Physical storage: one K and one V tensor per layer.
        # Shape: (num_blocks, block_size, num_heads, head_dim)
        self._k_blocks: list[torch.Tensor] = [
            torch.zeros(
                (num_blocks, block_size, num_heads, head_dim),
                dtype=dtype,
                device=self.device,
            )
            for _ in range(num_layers)
        ]
        self._v_blocks: list[torch.Tensor] = [
            torch.zeros(
                (num_blocks, block_size, num_heads, head_dim),
                dtype=dtype,
                device=self.device,
            )
            for _ in range(num_layers)
        ]

        self._free_blocks: list[int] = list(range(num_blocks))
        # sequence_id -> ordered list of physical block ids
        self._block_tables: dict[str, list[int]] = {}
        # sequence_id -> number of tokens actually written (context length)
        self._seq_lengths: dict[str, int] = {}
        # Reverse ownership map: physical_block_id -> (sequence_id, logical_index).
        # Kept in lockstep with _block_tables so ownership is O(1) inspectable and
        # allocator corruption (a block owned by two sequences) is detectable.
        self._block_owner: dict[int, tuple[str, int]] = {}
        # Phase 4A: physical_block_id -> reference count. Metadata layered onto
        # the existing allocator (NOT a second allocator / namespace). An
        # allocated block has refcount >= 1; a free block is ABSENT here
        # (refcount_of returns 0). Maintained in lockstep with _block_tables /
        # _block_owner / _free_blocks, all under _lock. In Phase 4A there is no
        # sharing yet, so every allocated block has refcount exactly 1.
        self._refcount: dict[int, int] = {}
        # Phase 4C: persistent (in-process) prefix index — METADATA ONLY. Maps a
        # deterministic chained block-hash key -> _PrefixEntry (physical block id
        # + validation token ids + chain link). The index does NOT own a physical
        # reference (Phase 4C decision): entries point at blocks kept alive by
        # ACTIVE sequence ownership and are removed when a block is reclaimed at
        # refcount 0. A reverse map enables O(1)-ish cleanup on reclamation. No
        # K/V tensors are stored here; PagedKVCache remains the sole physical
        # owner. Maintained in lockstep with the physical state under _lock.
        self._prefix_index: dict[str, "_PrefixEntry"] = {}
        self._block_to_prefix_keys: dict[int, set[str]] = {}
        # Phase 4E: prefix cache residency + LRU. A cache-resident block holds
        # exactly ONE cache reference (contributing 1 to refcount) regardless of
        # how many prefix keys alias it. _lru is keyed by PHYSICAL BLOCK ID
        # (residency is per-block); front = LRU, end = MRU. Cache-local stats.
        self._cache_resident: set[int] = set()
        self._lru: "OrderedDict[int, None]" = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_evictions = 0
        self._lock = threading.RLock()

    # ── Capacity / accounting ────────────────────────────────────────────────

    def num_free_blocks(self) -> int:
        with self._lock:
            return len(self._free_blocks)

    def can_allocate(self, n_blocks: int) -> bool:
        with self._lock:
            return len(self._free_blocks) >= n_blocks

    def utilization(self) -> float:
        with self._lock:
            used = self.num_blocks - len(self._free_blocks)
            return used / self.num_blocks if self.num_blocks else 0.0

    def blocks_for_sequence(self, sequence_id: str) -> list[int]:
        with self._lock:
            return list(self._block_tables.get(sequence_id, []))

    def sequence_length(self, sequence_id: str) -> int:
        with self._lock:
            return self._seq_lengths.get(sequence_id, 0)

    def has_sequence(self, sequence_id: str) -> bool:
        with self._lock:
            return sequence_id in self._block_tables

    # ── KVCapacityView contract (Phase 4 Step 4A-pre) ────────────────────────
    #
    # PagedKVCache is the single physical source of truth, so it also serves as
    # the tensor-free capacity view the Scheduler depends on
    # (src/kv_cache/capacity.py). These methods expose ONLY integers / the
    # ProjectedKVRequirement value object — never tensors, block tables, or
    # refcounts. In Step 4A-pre there is no prefix reuse and no eviction, so
    # reclaimable_blocks() == 0 and projected_new_blocks() reports no reuse
    # (new_blocks_required == total_blocks), preserving Phase 1-3 behavior.

    def free_blocks(self) -> int:
        """KVCapacityView: physical blocks immediately free (== num_free_blocks)."""
        return self.num_free_blocks()

    def reclaimable_blocks(self) -> int:
        """KVCapacityView: blocks reclaimable on demand — cache-resident blocks
        with ZERO active sequence references (Phase 4E). These are not in the free
        pool but can be evicted (their single cache reference released) to satisfy
        an allocation. Distinct from free_blocks(). O(resident blocks)."""
        with self._lock:
            return sum(
                1 for b in self._cache_resident if self._active_seq_refs(b) == 0
            )

    def projected_new_blocks(
        self, prompt_token_ids: list[int]
    ) -> "ProjectedKVRequirement":
        """KVCapacityView: project block requirement for a prompt. Step 4A-pre
        always reports no reuse (reusable_blocks == 0), so new_blocks_required
        equals total_blocks == ceil(len(prompt)/block_size)."""
        total = compute_total_blocks(len(prompt_token_ids), self.block_size)
        return ProjectedKVRequirement.no_reuse(total)

    def can_admit(
        self,
        req: "ProjectedKVRequirement",
        *,
        generation_reserve_blocks: int = 0,
    ) -> bool:
        """KVCapacityView: True if the request's NEW physical block requirement
        (plus optional generation reserve) fits in available capacity.

        available = free_blocks() + reclaimable_blocks(). With the Step 4A-pre
        defaults (reserve 0, reclaimable 0) this is exactly
        req.new_blocks_required <= free_blocks(), matching legacy admission.
        """
        if generation_reserve_blocks < 0:
            raise ValueError("generation_reserve_blocks must be non-negative")
        needed = req.new_blocks_required + generation_reserve_blocks
        available = self.free_blocks() + self.reclaimable_blocks()
        return needed <= available

    # ── Ownership / introspection ────────────────────────────────────────────
    #
    # These make the logical→physical mapping explicitly inspectable (Phase 2
    # §8): who owns a physical block, which logical slot it represents, and the
    # reverse (which physical block backs a sequence's logical block). They read
    # the authoritative allocator state; they never allocate or mutate.

    def _validate_block_id(self, block_id: int) -> None:
        """Raise PagedKVCacheError for a structurally invalid physical block id
        (negative or >= num_blocks). This is bounds protection independent of
        whether the block is currently allocated."""
        if not isinstance(block_id, int) or isinstance(block_id, bool):
            raise PagedKVCacheError(f"block id must be an int, got {block_id!r}")
        if block_id < 0 or block_id >= self.num_blocks:
            raise PagedKVCacheError(
                f"block id {block_id} out of range [0, {self.num_blocks})"
            )

    def is_allocated(self, block_id: int) -> bool:
        """True if the (valid) physical block is currently owned by a sequence."""
        self._validate_block_id(block_id)
        with self._lock:
            return block_id in self._block_owner

    def owner_of(self, block_id: int) -> str | None:
        """Return the sequence id that owns a physical block, or None if free.

        Raises PagedKVCacheError if the block id is structurally invalid.
        """
        self._validate_block_id(block_id)
        with self._lock:
            owner = self._block_owner.get(block_id)
            return owner[0] if owner is not None else None

    def logical_index_of(self, block_id: int) -> int | None:
        """Return the logical block index a physical block represents for its
        owning sequence, or None if the block is free.

        Raises PagedKVCacheError if the block id is structurally invalid.
        """
        self._validate_block_id(block_id)
        with self._lock:
            owner = self._block_owner.get(block_id)
            return owner[1] if owner is not None else None

    def physical_for_logical(self, sequence_id: str, logical_index: int) -> int:
        """Return the physical block id backing ``logical_index`` for a sequence.

        Raises PagedKVCacheError if the sequence is unknown/freed or the logical
        index is out of the sequence's allocated range.
        """
        if logical_index < 0:
            raise PagedKVCacheError(f"logical index must be non-negative, got {logical_index}")
        with self._lock:
            table = self._block_tables.get(sequence_id)
            if table is None:
                raise PagedKVCacheError(
                    f"sequence {sequence_id!r} has no allocation (freed or never allocated)"
                )
            if logical_index >= len(table):
                raise PagedKVCacheError(
                    f"logical block {logical_index} out of range for sequence "
                    f"{sequence_id!r} ({len(table)} logical blocks allocated)"
                )
            return table[logical_index]

    def ownership_map(self) -> dict[int, tuple[str, int]]:
        """Return a copy of the full reverse map: physical_block_id ->
        (sequence_id, logical_index). For inspection/tests."""
        with self._lock:
            return dict(self._block_owner)

    # ── Reference counting (Phase 4A) ────────────────────────────────────────
    #
    # The reference count is metadata on the physical block: how many legitimate
    # references currently depend on it. In Phase 4A there is no sharing, so an
    # allocated block always has refcount exactly 1 and a free block has refcount
    # 0 (represented by absence from _refcount). These primitives are O(1) and
    # are always called with _lock held by the enclosing operation.

    def refcount_of(self, block_id: int) -> int:
        """Return the reference count of a physical block (0 if free/unallocated).

        Raises PagedKVCacheError if the block id is structurally invalid.
        """
        self._validate_block_id(block_id)
        with self._lock:
            return self._refcount.get(block_id, 0)

    def refcount_map(self) -> dict[int, int]:
        """Return a copy of the reference-count map (allocated blocks only).
        Blocks absent from this map have refcount 0. For inspection/tests."""
        with self._lock:
            return dict(self._refcount)

    def _retain_block(self, block_id: int) -> int:
        """Increment a physical block's reference count by 1 and return the new
        count. Caller MUST hold _lock. In Phase 4A this is only used to move a
        freshly allocated block 0 -> 1."""
        new = self._refcount.get(block_id, 0) + 1
        self._refcount[block_id] = new
        return new

    def _release_block(self, block_id: int) -> int:
        """Decrement a physical block's reference count by 1 and return the new
        count. Caller MUST hold _lock.

        Never decrements below 0 (a block already at 0 / absent is a safe no-op,
        matching the existing idempotent-free contract). When the count reaches
        0 the block's ownership metadata is dropped and it is returned to the
        free pool. In Phase 4A ordinary release transitions 1 -> 0 (no sharing),
        so a released sequence's blocks always return to the pool.
        """
        current = self._refcount.get(block_id, 0)
        if current <= 0:
            # Already free / never referenced: safe no-op (double-release guard).
            self._refcount.pop(block_id, None)
            return 0
        new = current - 1
        if new == 0:
            # Last reference gone: drop metadata and reclaim the physical block.
            # Phase 4C: before returning the block to the free pool, remove every
            # prefix-index entry pointing at it so the index can never return a
            # freed block (no dangling index -> freed reference).
            self._purge_prefix_keys_for_block(block_id)
            self._refcount.pop(block_id, None)
            self._block_owner.pop(block_id, None)
            self._free_blocks.append(block_id)
        else:
            self._refcount[block_id] = new
        return new

    def _purge_prefix_keys_for_block(self, block_id: int) -> None:
        """Remove all prefix-index entries pointing at a physical block. Caller
        MUST hold _lock. Used during reclamation so the index never references a
        freed block."""
        keys = self._block_to_prefix_keys.pop(block_id, None)
        if not keys:
            return
        for key in keys:
            entry = self._prefix_index.get(key)
            if entry is not None and entry.physical_block_id == block_id:
                self._prefix_index.pop(key, None)

    def _copy_on_write_block(self, sequence_id: str, logical_index: int) -> int:
        """Copy-on-write the physical block at a sequence's logical index if it is
        SHARED (refcount > 1). Caller MUST hold _lock.

        If the block is private (refcount == 1), returns it unchanged (no copy).
        If shared, allocates a NEW physical block, copies ALL layers' K/V storage
        from the old block into it, replaces the sequence's block-table entry with
        the new block (refcount 1), and releases the old block's reference (which
        stays allocated for the remaining sharers). Returns the resulting physical
        block id (the new private block when COW occurred, else the original).

        Transactional: if allocation fails, nothing changes (PagedKVCacheError is
        raised, the sequence still references the old shared block). The copy is
        performed only after the new block is reserved; if the copy raised, the
        new block is returned to the free pool and the table is left untouched.

        The prefix index is NOT modified: the COW copy is a mutated/private block
        and is never registered; the original block keeps its index entry (it
        still represents the canonical immutable prefix for the other sharers).
        """
        table = self._block_tables.get(sequence_id)
        if table is None:
            raise PagedKVCacheError(
                f"sequence {sequence_id!r} has no allocation"
            )
        if logical_index < 0 or logical_index >= len(table):
            raise PagedKVCacheError(
                f"logical block {logical_index} out of range for {sequence_id!r}"
            )
        old_block = table[logical_index]
        if self._refcount.get(old_block, 0) <= 1:
            return old_block  # private: no COW needed

        # Reserve a NEW physical block (fails cleanly if pool is exhausted).
        if len(self._free_blocks) < 1:
            raise PagedKVCacheError(
                f"copy-on-write requires a free block but the pool is exhausted "
                f"(cannot copy shared block {old_block})"
            )
        new_block = self._free_blocks.pop()
        try:
            # Copy the COMPLETE block storage for every layer (K and V).
            for layer in range(self.num_layers):
                self._k_blocks[layer][new_block].copy_(self._k_blocks[layer][old_block])
                self._v_blocks[layer][new_block].copy_(self._v_blocks[layer][old_block])
        except Exception:
            # Copy failed: return the reserved block, leave everything unchanged.
            self._free_blocks.append(new_block)
            raise

        # Commit: swap the table entry, establish new block's metadata, release
        # the old reference. Order chosen so no inconsistent state is observable
        # (all under _lock).
        table[logical_index] = new_block
        self._block_owner[new_block] = (sequence_id, logical_index)
        self._retain_block(new_block)          # new block -> refcount 1
        self._release_block(old_block)          # old shared block -> refcount-1
        return new_block

    def assert_refcount_invariants(self) -> None:
        """Verify the Phase 4A reference-count invariants against the live state.
        Intended for tests/debugging; O(num_blocks). Raises AssertionError on
        violation. Safe to call at any lifecycle point."""
        with self._lock:
            free_set = set(self._free_blocks)
            # 1. free list has no duplicates
            assert len(free_set) == len(self._free_blocks), "duplicate free-list entries"
            # 2. no negative refcounts; every recorded refcount >= 1
            for b, rc in self._refcount.items():
                assert rc >= 1, f"block {b} has non-positive refcount {rc}"
                assert 0 <= b < self.num_blocks, f"refcount for invalid block {b}"
            # 3. free  <=>  refcount 0 (absent) and not owned
            for b in free_set:
                assert b not in self._refcount, f"free block {b} still has a refcount"
                assert b not in self._block_owner, f"free block {b} still owned"
            # 4. allocated (owned) <=> refcount >= 1 and not free
            for b in self._block_owner:
                assert b not in free_set, f"owned block {b} also in free list"
                assert self._refcount.get(b, 0) >= 1, f"owned block {b} has no refcount"
            # 5. refcount keys and owner keys coincide. _block_owner records the
            # CANONICAL (first) allocator of each distinct physical block; the
            # count of live references is in _refcount. Both are keyed by the set
            # of currently-allocated distinct physical blocks, so their key sets
            # coincide whether a block is private (refcount 1) or shared (>=2).
            assert set(self._refcount.keys()) == set(self._block_owner.keys()), (
                "refcount and ownership key sets diverged"
            )
            # 6. conservation
            n_alloc = len(self._block_owner)
            assert len(free_set) + n_alloc == self.num_blocks, "conservation violated"
            assert len(free_set) == self.num_blocks - len(self._refcount), (
                "free count != blocks with refcount 0"
            )

    # ── Prefix block sharing (Phase 4B) ──────────────────────────────────────
    #
    # Genuine physical sharing: a target sequence's block table references the
    # SAME physical block id as a source sequence, and the block's refcount is
    # incremented. NO KV tensor is copied. Only COMPLETE immutable blocks are
    # shared. Writing into a shared block is rejected by ``append`` (no COW).

    def sharers_of(self, block_id: int) -> list[str]:
        """Return the list of sequence ids whose block table currently references
        a physical block (derived from the authoritative _block_tables). For a
        private block this has length 1; for a shared block, length == refcount.

        Raises PagedKVCacheError if the block id is structurally invalid.
        """
        self._validate_block_id(block_id)
        with self._lock:
            return [sid for sid, table in self._block_tables.items() if block_id in table]

    def _full_blocks_of(self, sequence_id: str) -> int:
        """Number of COMPLETE (fully written) physical blocks a sequence has.
        Caller MUST hold _lock. A block is complete iff block_size tokens have
        been written into it, i.e. floor(seq_length / block_size)."""
        length = self._seq_lengths.get(sequence_id, 0)
        return length // self.block_size

    def _share_block(self, block_id: int, target_sequence_id: str, logical_index: int) -> None:
        """Attach an already-allocated physical block to a target sequence at a
        given logical index, incrementing its reference count. Caller MUST hold
        _lock. No tensor copy. Does NOT change _block_owner (which records the
        canonical/first allocator)."""
        table = self._block_tables.setdefault(target_sequence_id, [])
        if logical_index != len(table):
            raise PagedKVCacheError(
                f"share must append at the next logical index {len(table)} for "
                f"{target_sequence_id!r}, got {logical_index}"
            )
        table.append(block_id)
        self._retain_block(block_id)

    def share_prefix_blocks(
        self, source_sequence_id: str, target_sequence_id: str, n_blocks: int
    ) -> list[int]:
        """Share the first ``n_blocks`` COMPLETE physical blocks of the source
        sequence with the target sequence.

        The target must currently have no allocation (fresh sequence). On success
        the target's block table references the SAME physical block ids as the
        source (refcount incremented per block, no tensor copy) and the target's
        context length is set to ``n_blocks * block_size`` so its logical
        positions line up with the shared prefix.

        Raises PagedKVCacheError (leaving state unchanged) if: the source is
        unknown, the source has fewer than ``n_blocks`` COMPLETE blocks, the
        target already has an allocation, or ``n_blocks`` is invalid. Rolls back
        any partial sharing on failure.
        """
        if n_blocks < 0:
            raise ValueError("n_blocks must be non-negative")
        with self._lock:
            src_table = self._block_tables.get(source_sequence_id)
            if src_table is None:
                raise PagedKVCacheError(
                    f"source sequence {source_sequence_id!r} has no allocation"
                )
            if self._block_tables.get(target_sequence_id):
                raise PagedKVCacheError(
                    f"target sequence {target_sequence_id!r} already has an "
                    f"allocation; prefix sharing requires a fresh target"
                )
            src_full = self._full_blocks_of(source_sequence_id)
            if n_blocks > src_full:
                raise PagedKVCacheError(
                    f"cannot share {n_blocks} blocks: source has only {src_full} "
                    f"COMPLETE block(s) (only complete blocks are shareable)"
                )
            if n_blocks == 0:
                return []
            shared = src_table[:n_blocks]
            # Perform the attach+retain; roll back fully on any error.
            attached: list[int] = []
            try:
                for logical_index, block_id in enumerate(shared):
                    self._share_block(block_id, target_sequence_id, logical_index)
                    attached.append(block_id)
                # Set the target's context length to the shared prefix length so
                # future appends land in NEW private blocks after the prefix.
                self._seq_lengths[target_sequence_id] = n_blocks * self.block_size
                return list(shared)
            except Exception:
                # Roll back: release what we attached and drop a fresh target table.
                for block_id in attached:
                    self._release_block(block_id)
                tbl = self._block_tables.get(target_sequence_id)
                if tbl is not None:
                    del tbl[: len(attached)]
                    if not tbl:
                        self._block_tables.pop(target_sequence_id, None)
                self._seq_lengths.pop(target_sequence_id, None)
                raise

    def matching_complete_prefix_blocks(
        self, tokens_a: list[int], tokens_b: list[int]
    ) -> int:
        """Return the number of leading COMPLETE, byte-identical blocks shared by
        two token id sequences at this cache's block size. Deterministic and pure
        (exact token-id comparison; NO process-randomized hash()). A partial
        final block is never counted (only complete blocks are shareable)."""
        b = self.block_size
        matched = 0
        limit = min(len(tokens_a), len(tokens_b))
        # Count leading equal tokens, but only whole blocks count.
        i = 0
        while i < limit and tokens_a[i] == tokens_b[i]:
            i += 1
        matched = i
        return matched // b

    def share_matching_prefix(
        self,
        source_sequence_id: str,
        target_sequence_id: str,
        source_tokens: list[int],
        target_tokens: list[int],
    ) -> list[int]:
        """Convenience: share exactly the complete, byte-identical leading prefix
        blocks of two token sequences (bounded by the source's COMPLETE blocks).
        Returns the shared physical block ids (possibly empty)."""
        n = self.matching_complete_prefix_blocks(source_tokens, target_tokens)
        with self._lock:
            n = min(n, self._full_blocks_of(source_sequence_id))
        return self.share_prefix_blocks(source_sequence_id, target_sequence_id, n)

    @staticmethod
    def block_hash(token_ids: list[int], parent_hash: str = "") -> str:
        """Deterministic content hash of a block's token ids, optionally chained
        to a parent-block hash. Uses blake2b (deterministic across processes —
        NOT Python's process-randomized hash()). Provided as a seed for the
        future Phase 4C persistent prefix index; NOT wired into any persistent
        cache in Phase 4B."""
        import hashlib

        h = hashlib.blake2b(digest_size=16)
        if parent_hash:
            h.update(parent_hash.encode("ascii"))
            h.update(b"|")
        h.update(",".join(str(t) for t in token_ids).encode("ascii"))
        return h.hexdigest()

    # ── Prefix index (Phase 4C) — metadata-only automatic discovery ──────────
    #
    # The index maps deterministic chained block-hash keys to physical blocks.
    # It holds NO independent physical reference (blocks stay alive via active
    # sequence ownership) and is cleaned up on reclamation. All methods run under
    # _lock. Lookup is O(matched complete blocks); no sequence/index scan.

    def _complete_block_token_slices(self, token_ids: list[int]) -> list[list[int]]:
        """Split token_ids into COMPLETE block_size-sized slices (drops any
        partial final block). Pure helper."""
        b = self.block_size
        n_complete = len(token_ids) // b
        return [token_ids[i * b : (i + 1) * b] for i in range(n_complete)]

    def register_prefix(self, sequence_id: str, token_ids: list[int]) -> int:
        """Register the sequence's COMPLETE prefix blocks in the prefix index.

        MUST be called only AFTER the blocks' KV has been fully written
        (registration timing §8). Registers, in order, each complete block whose
        KV is present (bounded by both len(token_ids)//block_size and the
        sequence's written complete blocks), keyed by the deterministic chained
        block hash. Returns the number of blocks registered/confirmed.

        Idempotent and first-writer-wins: re-registering the same key to the same
        physical block is a no-op; a key already bound to a DIFFERENT live block
        is left untouched (no corruption — the caller simply keeps its own block).
        Only registers a block if it currently has refcount >= 1 (allocated).
        """
        with self._lock:
            table = self._block_tables.get(sequence_id)
            if table is None:
                raise PagedKVCacheError(
                    f"sequence {sequence_id!r} has no allocation"
                )
            slices = self._complete_block_token_slices(token_ids)
            # Only register blocks whose KV is actually written AND present in the
            # sequence's table.
            n = min(len(slices), self._full_blocks_of(sequence_id), len(table))
            registered = 0
            parent = ""
            for i in range(n):
                blk_tokens = slices[i]
                key = self.block_hash(blk_tokens, parent_hash=parent)
                block_id = table[i]
                existing = self._prefix_index.get(key)
                if existing is None:
                    if self._refcount.get(block_id, 0) >= 1:
                        entry = _PrefixEntry(
                            block_hash=key,
                            physical_block_id=block_id,
                            block_index=i,
                            parent_hash=parent,
                            token_ids=tuple(blk_tokens),
                        )
                        self._prefix_index[key] = entry
                        self._block_to_prefix_keys.setdefault(block_id, set()).add(key)
                        # Phase 4E: acquire the SINGLE cache residency reference
                        # for this block (idempotent — a block already resident
                        # via another key does not gain a second cache ref; only
                        # its LRU recency is refreshed). refcount += 1 on first
                        # residency.
                        self._retain_cache_block(block_id)
                        registered += 1
                elif existing.physical_block_id == block_id:
                    # already registered to this block: no second cache ref; just
                    # refresh LRU recency.
                    self._touch_lru(block_id)
                    registered += 1
                # else: key bound to a different live block -> first-writer-wins,
                # leave it; the current sequence keeps its own physical block.
                parent = key
            return registered

    def lookup_prefix(self, token_ids: list[int]) -> list[int]:
        """Return the physical block ids of the LONGEST cached complete-block
        prefix matching ``token_ids`` (possibly empty).

        Walks complete blocks in order, computing the chained hash for each; a
        block matches iff its key is indexed, the stored token ids equal the
        block's tokens (collision validation), and the physical block is still
        allocated (refcount >= 1). Stops at the first miss. O(matched blocks).
        """
        with self._lock:
            slices = self._complete_block_token_slices(token_ids)
            out: list[int] = []
            parent = ""
            for blk_tokens in slices:
                key = self.block_hash(blk_tokens, parent_hash=parent)
                entry = self._prefix_index.get(key)
                if entry is None:
                    break
                # Collision validation + liveness check.
                if tuple(blk_tokens) != entry.token_ids:
                    break
                if self._refcount.get(entry.physical_block_id, 0) < 1:
                    break
                out.append(entry.physical_block_id)
                parent = key
            # Phase 4E: a hit promotes the matched cache-resident blocks to MRU
            # and records a hit; a miss (no matched block) records a miss and
            # leaves cache/LRU unchanged.
            if out:
                self._cache_hits += 1
                for b in out:
                    self._touch_lru(b)
            else:
                self._cache_misses += 1
            return out

    def discover_and_share_prefix(
        self, target_sequence_id: str, token_ids: list[int]
    ) -> list[int]:
        """Automatic prefix discovery + reuse: find the longest cached complete
        prefix for ``token_ids`` and attach those SAME physical blocks to the
        target (incrementing their refcounts via the Phase 4B retain/attach
        path). Returns the shared physical block ids (possibly empty).

        Consumes ZERO new physical blocks. The target must be fresh (no existing
        allocation). Rolls back fully on any error.
        """
        with self._lock:
            blocks = self.lookup_prefix(token_ids)
            if not blocks:
                return []
            if self._block_tables.get(target_sequence_id):
                raise PagedKVCacheError(
                    f"target sequence {target_sequence_id!r} already has an "
                    f"allocation; prefix reuse requires a fresh target"
                )
            attached: list[int] = []
            try:
                for logical_index, block_id in enumerate(blocks):
                    self._share_block(block_id, target_sequence_id, logical_index)
                    attached.append(block_id)
                self._seq_lengths[target_sequence_id] = len(blocks) * self.block_size
                return list(blocks)
            except Exception:
                for block_id in attached:
                    self._release_block(block_id)
                tbl = self._block_tables.get(target_sequence_id)
                if tbl is not None:
                    del tbl[: len(attached)]
                    if not tbl:
                        self._block_tables.pop(target_sequence_id, None)
                self._seq_lengths.pop(target_sequence_id, None)
                raise

    def prefix_index_size(self) -> int:
        """Number of entries currently in the prefix index."""
        with self._lock:
            return len(self._prefix_index)

    def prefix_index_map(self) -> dict[str, int]:
        """Copy of the prefix index as key -> physical_block_id (for tests)."""
        with self._lock:
            return {k: e.physical_block_id for k, e in self._prefix_index.items()}

    def assert_prefix_index_invariants(self) -> None:
        """Verify the Phase 4C index invariants against live state. O(index).
        Raises AssertionError on violation."""
        with self._lock:
            free_set = set(self._free_blocks)
            for key, entry in self._prefix_index.items():
                b = entry.physical_block_id
                # points to a valid, allocated, referenced block
                assert 0 <= b < self.num_blocks, f"index entry {key} -> invalid block {b}"
                assert b not in free_set, f"index entry {key} -> FREE block {b}"
                assert self._refcount.get(b, 0) >= 1, f"index entry {key} -> block {b} refcount<1"
                assert b in self._block_owner, f"index entry {key} -> unallocated block {b}"
                assert len(entry.token_ids) == self.block_size, "indexed block not complete"
                # reverse map consistency
                assert key in self._block_to_prefix_keys.get(b, set()), (
                    f"reverse map missing key {key} for block {b}"
                )
            # no index key points to a refcount-0 / free block (checked above);
            # reverse map keys all present in the forward index
            for b, keys in self._block_to_prefix_keys.items():
                for key in keys:
                    e = self._prefix_index.get(key)
                    assert e is not None and e.physical_block_id == b, (
                        f"stale reverse-map entry {key} -> {b}"
                    )

    # ── Prefix cache residency + LRU eviction (Phase 4E) ─────────────────────
    #
    # A cache-resident block holds exactly ONE cache reference (contributing 1 to
    # the single authoritative refcount) regardless of how many prefix keys alias
    # it. Eviction operates on the PHYSICAL BLOCK: it removes all the block's
    # prefix keys and its single cache reference together, only when the block has
    # zero active sequence references. All methods run under _lock.

    def _active_seq_refs(self, block_id: int) -> int:
        """Number of ACTIVE sequence block-table references to a block (excludes
        the cache reference). Caller MUST hold _lock."""
        total = self._refcount.get(block_id, 0)
        return total - (1 if block_id in self._cache_resident else 0)

    def _retain_cache_block(self, block_id: int) -> None:
        """Acquire the (single) cache residency reference for a block and mark it
        MRU. Idempotent: if already resident, only touches LRU. Caller MUST hold
        _lock."""
        if block_id in self._cache_resident:
            self._touch_lru(block_id)
            return
        self._cache_resident.add(block_id)
        self._retain_block(block_id)          # refcount += 1 (the cache ref)
        self._lru[block_id] = None
        self._lru.move_to_end(block_id)       # MRU

    def _release_cache_block(self, block_id: int) -> None:
        """Release the cache residency reference for a block. Caller MUST hold
        _lock. Drops LRU membership and decrements refcount (reclaimed to the free
        pool if it reaches 0). No-op if the block is not cache-resident."""
        if block_id not in self._cache_resident:
            return
        self._cache_resident.discard(block_id)
        self._lru.pop(block_id, None)
        self._release_block(block_id)         # refcount -= 1 (reclaim if 0)

    def _touch_lru(self, block_id: int) -> None:
        """Promote a cache-resident block to MRU. Caller MUST hold _lock."""
        if block_id in self._lru:
            self._lru.move_to_end(block_id)

    def _drop_all_keys_for_block(self, block_id: int) -> None:
        """Remove every prefix-index key pointing at a block (and the reverse-map
        entry). Caller MUST hold _lock. Does NOT touch the cache reference."""
        keys = self._block_to_prefix_keys.pop(block_id, None)
        if not keys:
            return
        for key in keys:
            entry = self._prefix_index.get(key)
            if entry is not None and entry.physical_block_id == block_id:
                self._prefix_index.pop(key, None)

    def evict_lru(self) -> int | None:
        """Evict the least-recently-used EVICTABLE cache-resident block (one with
        zero active sequence references), reclaiming its physical block. Skips
        (does not evict) resident blocks that still have active references,
        preserving their LRU position. Removes all the evicted block's prefix keys
        and its single cache reference. Returns the evicted physical block id, or
        None if nothing is evictable.
        """
        with self._lock:
            for block_id in list(self._lru.keys()):  # front = LRU first
                if self._active_seq_refs(block_id) == 0:
                    # Evictable: drop keys + cache ref (which reclaims at 0).
                    self._drop_all_keys_for_block(block_id)
                    self._release_cache_block(block_id)
                    self._cache_evictions += 1
                    return block_id
                # else: active — never evict; leave its LRU position untouched.
            return None

    def evict_until_free(self, required_blocks: int) -> int:
        """Evict LRU cache-resident (inactive) blocks until at least
        ``required_blocks`` are free, or no evictable block remains. Returns the
        number of blocks evicted. Never evicts an active block."""
        if required_blocks < 0:
            raise ValueError("required_blocks must be non-negative")
        with self._lock:
            evicted = 0
            while len(self._free_blocks) < required_blocks:
                block_id = self.evict_lru()
                if block_id is None:
                    break
                evicted += 1
            return evicted

    def cache_stats(self) -> dict:
        """Return cache-local statistics (Phase 4E)."""
        with self._lock:
            resident = list(self._cache_resident)
            active_refs = sum(self._active_seq_refs(b) for b in resident)
            reclaimable = sum(1 for b in resident if self._active_seq_refs(b) == 0)
            return {
                "entries": len(self._prefix_index),
                "resident_blocks": len(resident),
                "active_references": active_refs,
                "reclaimable_blocks": reclaimable,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "evictions": self._cache_evictions,
            }

    def is_cache_resident(self, block_id: int) -> bool:
        """True if a block currently holds the cache residency reference."""
        self._validate_block_id(block_id)
        with self._lock:
            return block_id in self._cache_resident

    def lru_order(self) -> list[int]:
        """Current LRU order of cache-resident blocks, front=LRU..end=MRU (tests)."""
        with self._lock:
            return list(self._lru.keys())

    def assert_prefix_cache_invariants(self) -> None:
        """Verify the Phase 4E cache/refcount invariants. O(num_blocks). Raises
        AssertionError on violation."""
        with self._lock:
            # 4C index invariants still hold.
            self.assert_prefix_index_invariants()
            free_set = set(self._free_blocks)

            # refcount(b) == active_seq_refs(b) + cache_ref(b) for all allocated.
            for b, rc in self._refcount.items():
                active = sum(1 for t in self._block_tables.values() if b in t)
                cache = 1 if b in self._cache_resident else 0
                assert rc == active + cache, (
                    f"block {b}: refcount {rc} != active {active} + cache {cache}"
                )

            # cache-resident blocks: allocated, valid, LRU present, >=1 prefix key.
            for b in self._cache_resident:
                assert b not in free_set, f"cache-resident block {b} is free"
                assert self._refcount.get(b, 0) >= 1, f"cache-resident {b} refcount<1"
                assert b in self._lru, f"cache-resident {b} missing from LRU"
                assert self._block_to_prefix_keys.get(b), (
                    f"cache-resident {b} has no prefix key"
                )

            # LRU membership == cache residency (no dangling LRU entries).
            assert set(self._lru.keys()) == set(self._cache_resident), (
                "LRU set diverged from cache residency"
            )

            # every prefix-index block is cache-resident (residency backs index).
            for _key, entry in self._prefix_index.items():
                assert entry.physical_block_id in self._cache_resident, (
                    f"indexed block {entry.physical_block_id} not cache-resident"
                )

            # free blocks: no refcount, no residency, no index key, no LRU entry.
            for b in free_set:
                assert self._refcount.get(b, 0) == 0
                assert b not in self._cache_resident
                assert b not in self._lru
                assert b not in self._block_to_prefix_keys

    # ── Storage-identity instrumentation ─────────────────────────────────────
    #
    # These expose the *actual* backing tensor storage so tests can prove that a
    # physical block id selects real, fixed, reusable tensor memory — not a
    # freshly allocated tensor per sequence (Phase 2 §27).

    def storage_data_ptr(self, layer: int, which: str = "k") -> int:
        """Return the ``data_ptr()`` of the backing K or V storage tensor for a
        layer. Because storage is pre-allocated once, this pointer is stable for
        the lifetime of the cache; reuse of a block id therefore reuses the same
        underlying memory."""
        if layer < 0 or layer >= self.num_layers:
            raise PagedKVCacheError(f"layer {layer} out of range [0, {self.num_layers})")
        store = self._k_blocks if which == "k" else self._v_blocks
        return store[layer].data_ptr()

    def physical_block_view(
        self, layer: int, block_id: int, which: str = "k"
    ) -> torch.Tensor:
        """Return a *view* (not a copy) of one physical block's storage for a
        layer, shaped (block_size, num_heads, head_dim). Writes through this view
        mutate the real cache; used by tests to inspect/verify physical contents
        directly. Bounds-checked."""
        self._validate_block_id(block_id)
        if layer < 0 or layer >= self.num_layers:
            raise PagedKVCacheError(f"layer {layer} out of range [0, {self.num_layers})")
        store = self._k_blocks if which == "k" else self._v_blocks
        return store[layer][block_id]

    def describe(self) -> dict:
        """Return a snapshot of physical cache configuration and live state for
        instrumentation/tests: shapes, dtype, device, capacity and occupancy."""
        with self._lock:
            return {
                "num_layers": self.num_layers,
                "num_blocks": self.num_blocks,
                "block_size": self.block_size,
                "num_heads": self.num_heads,
                "head_dim": self.head_dim,
                "dtype": str(self.dtype),
                "device": str(self.device),
                "block_storage_shape": tuple(self._k_blocks[0].shape),
                "free_blocks": len(self._free_blocks),
                "allocated_blocks": self.num_blocks - len(self._free_blocks),
                "sequences": len(self._block_tables),
                "utilization": (self.num_blocks - len(self._free_blocks)) / self.num_blocks
                if self.num_blocks else 0.0,
            }

    # ── Allocation / release ──────────────────────────────────────────────────

    def allocate(self, sequence_id: str, n_blocks: int) -> list[int]:
        """Allocate n_blocks physical blocks and append them to the sequence's
        block table. Growing an existing sequence appends new blocks.

        Raises PagedKVCacheError if insufficient blocks are free.
        """
        if n_blocks < 0:
            raise ValueError("n_blocks must be non-negative")
        with self._lock:
            if len(self._free_blocks) < n_blocks:
                # Phase 4E: allocation pressure — try to reclaim capacity by
                # evicting inactive LRU cache-resident blocks, then retry. This is
                # the ONLY place eviction is auto-triggered. Active blocks are
                # never evicted (evict_until_free skips them).
                self.evict_until_free(n_blocks)
            if len(self._free_blocks) < n_blocks:
                raise PagedKVCacheError(
                    f"Cannot allocate {n_blocks} blocks: only "
                    f"{len(self._free_blocks)} free "
                    f"({self.reclaimable_blocks()} reclaimable)."
                )
            allocated = [self._free_blocks.pop() for _ in range(n_blocks)]
            table = self._block_tables.setdefault(sequence_id, [])
            base_logical = len(table)
            table.extend(allocated)
            self._seq_lengths.setdefault(sequence_id, 0)
            # Maintain the reverse ownership map. The logical index of each newly
            # allocated block is its position in the (now extended) block table.
            for offset, block_id in enumerate(allocated):
                self._block_owner[block_id] = (sequence_id, base_logical + offset)
                # Phase 4A: a freshly allocated block gets refcount 1 (0 -> 1).
                self._retain_block(block_id)
            return allocated

    def ensure_capacity(self, sequence_id: str, n_tokens: int) -> None:
        """Ensure the sequence owns enough blocks to hold n_tokens tokens.

        Allocates additional blocks as needed. Raises PagedKVCacheError if the
        pool cannot satisfy the growth (exhaustion).
        """
        with self._lock:
            have_blocks = len(self._block_tables.get(sequence_id, []))
            need_blocks = (n_tokens + self.block_size - 1) // self.block_size
            if need_blocks > have_blocks:
                self.allocate(sequence_id, need_blocks - have_blocks)

    def free(self, sequence_id: str) -> None:
        """Release all blocks owned by a sequence back to the free pool.

        Idempotent: freeing an unknown/already-freed sequence is a no-op
        (double-free safe). After free, the sequence's blocks may be reused
        by other sequences; any subsequent read/write for this sequence
        raises PagedKVCacheError (use-after-free protection).
        """
        with self._lock:
            table = self._block_tables.pop(sequence_id, None)
            if table is None:
                return  # idempotent no-op
            self._seq_lengths.pop(sequence_id, None)
            # Phase 4A/4B: release each referenced block exactly once. A private
            # block transitions 1 -> 0 and is reclaimed. A SHARED block (refcount
            # >= 2) transitions to >= 1 and stays allocated for the other
            # sharers. The decrement never goes negative (double-release guard).
            for block_id in table:
                new_rc = self._release_block(block_id)
                # If the block survives but its recorded canonical owner was THIS
                # (now-freed) sequence, reassign canonical ownership to a
                # surviving sharer so ownership introspection never points at a
                # freed sequence. (Canonical owner is introspection metadata; the
                # authoritative reference count and block tables are unaffected.)
                if new_rc > 0:
                    owner = self._block_owner.get(block_id)
                    if owner is not None and owner[0] == sequence_id:
                        for sid, tbl in self._block_tables.items():
                            if block_id in tbl:
                                self._block_owner[block_id] = (sid, tbl.index(block_id))
                                break

    def reset(self) -> None:
        """Release everything back to the free pool."""
        with self._lock:
            self._block_tables.clear()
            self._seq_lengths.clear()
            self._block_owner.clear()
            self._refcount.clear()
            self._prefix_index.clear()
            self._block_to_prefix_keys.clear()
            # Phase 4E: clear cache residency, LRU, and cache-local statistics.
            self._cache_resident.clear()
            self._lru.clear()
            self._cache_hits = 0
            self._cache_misses = 0
            self._cache_evictions = 0
            self._free_blocks = list(range(self.num_blocks))

    # ── Physical read / write ──────────────────────────────────────────────────

    def _physical_index(self, table: list[int], token_pos: int) -> tuple[int, int]:
        """Map a logical token position to (block_id, slot). Bounds-checked."""
        block_idx = token_pos // self.block_size
        slot = token_pos % self.block_size
        if block_idx >= len(table):
            raise PagedKVCacheError(
                f"token position {token_pos} out of allocated range "
                f"({len(table)} blocks, capacity {len(table) * self.block_size})"
            )
        return table[block_idx], slot

    def append(
        self,
        sequence_id: str,
        layer_kv: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Append KV state for newly produced tokens into physical blocks.

        Args:
            sequence_id: owner sequence.
            layer_kv: per-layer (key, value) tensors for the NEW tokens only,
                each shaped (num_new_tokens, num_heads, head_dim). All layers
                must agree on num_new_tokens.

        Grows the sequence's block allocation as needed, writes the KV into the
        correct physical slots, and advances the sequence length.

        Raises PagedKVCacheError on use-after-free or exhaustion.
        """
        if len(layer_kv) != self.num_layers:
            raise PagedKVCacheError(
                f"expected {self.num_layers} layers, got {len(layer_kv)}"
            )
        num_new = layer_kv[0][0].shape[0]
        with self._lock:
            if sequence_id not in self._block_tables:
                # Never allocated, or freed (use-after-free)
                raise PagedKVCacheError(
                    f"sequence {sequence_id!r} has no allocation "
                    f"(freed or never allocated)"
                )
            start = self._seq_lengths.get(sequence_id, 0)
            new_len = start + num_new
            table = self._block_tables[sequence_id]

            # Phase 4D copy-on-write: a write must never mutate a physical block
            # that is currently SHARED (refcount > 1). Instead of rejecting the
            # write (Phase 4B), we copy each shared target block to a NEW private
            # block for THIS sequence, then write into the private copy. Other
            # sharers keep the original block unchanged. A private block
            # (refcount == 1) is written directly — no copy. In correct use
            # (append after a complete shared prefix), new tokens land in freshly
            # allocated private blocks, so COW is not triggered; it is the
            # correctness backstop for any write that targets a shared block.
            #
            # COW is done FIRST — before ensure_capacity grows the table — so that
            # a capacity failure during COW leaves the sequence's table,
            # refcounts, and KV data completely unchanged (transactional). Only
            # ALREADY-EXISTING logical blocks can be shared; new blocks allocated
            # by ensure_capacity are always private (refcount 1). We COW only the
            # touched, pre-existing, shared blocks.
            touched_logical = sorted({(start + i) // self.block_size for i in range(num_new)})
            for logical_index in touched_logical:
                if logical_index < len(table) and self._refcount.get(table[logical_index], 0) > 1:
                    self._copy_on_write_block(sequence_id, logical_index)

            # Grow AFTER COW so newly allocated suffix blocks are private.
            self.ensure_capacity(sequence_id, new_len)
            table = self._block_tables[sequence_id]

            for layer, (k, v) in enumerate(layer_kv):
                if k.shape[0] != num_new or v.shape[0] != num_new:
                    raise PagedKVCacheError("inconsistent num_new_tokens across layers")
                for i in range(num_new):
                    block_id, slot = self._physical_index(table, start + i)
                    self._k_blocks[layer][block_id, slot] = k[i].to(self.dtype)
                    self._v_blocks[layer][block_id, slot] = v[i].to(self.dtype)

            self._seq_lengths[sequence_id] = new_len

    def gather(
        self, sequence_id: str
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Reconstruct a contiguous per-layer (key, value) view for a sequence.

        Returns per-layer tensors shaped (num_heads, seq_len, head_dim), gathered
        from the sequence's physical blocks — this is the contiguous bridge that
        feeds stock HF attention.

        Raises PagedKVCacheError on use-after-free.
        """
        with self._lock:
            if sequence_id not in self._block_tables:
                raise PagedKVCacheError(
                    f"sequence {sequence_id!r} has no allocation "
                    f"(freed or never allocated)"
                )
            table = self._block_tables[sequence_id]
            seq_len = self._seq_lengths.get(sequence_id, 0)
            out: list[tuple[torch.Tensor, torch.Tensor]] = []
            for layer in range(self.num_layers):
                if seq_len == 0:
                    k = torch.zeros(
                        (self.num_heads, 0, self.head_dim),
                        dtype=self.dtype, device=self.device,
                    )
                    v = torch.zeros_like(k)
                    out.append((k, v))
                    continue
                # Collect the physical slots holding real tokens.
                ks = []
                vs = []
                for pos in range(seq_len):
                    block_id, slot = self._physical_index(table, pos)
                    ks.append(self._k_blocks[layer][block_id, slot])  # (heads, dim)
                    vs.append(self._v_blocks[layer][block_id, slot])
                # Stack -> (seq, heads, dim) then permute -> (heads, seq, dim)
                k = torch.stack(ks, dim=0).permute(1, 0, 2).contiguous()
                v = torch.stack(vs, dim=0).permute(1, 0, 2).contiguous()
                out.append((k, v))
            return out
