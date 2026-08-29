"""Scheduler — admission control, batch composition, and step loop.

Implements design.md §2.2: the step loop that evicts finished sequences,
admits new ones via the pluggable policy, and returns the active batch.

Phase 4 Step 4A-pre (allocator reconciliation)
----------------------------------------------
The Scheduler no longer owns or drives an independent physical allocator. It
depends ONLY on the tensor-free ``KVCapacityView`` contract
(src/kv_cache/capacity.py): it reads free capacity, projects a request's NEW
physical block requirement, and asks ``can_admit`` — never touching tensors,
block tables, or refcounts. There is exactly ONE physical free list, owned by
``PagedKVCache`` (the single source of truth). Physical allocation still happens
at the existing site (WorkerLoop → InferenceEngine → PagedKVCache) at prefill;
physical release still happens via the ``on_evict`` hook. The Scheduler performs
NO shadow allocation.

Cross-module contract: the Scheduler asks the capacity view "can this request be
admitted given the physical KV resources that will actually be required?" and
admits accordingly. It does not import torch, PagedKVCache, or InferenceEngine.
"""

from __future__ import annotations

import threading
from collections import deque

from ..kv_cache.capacity import KVCapacityView
from .policy import SchedulingPolicy
from .request import Sequence, SequenceState


class Scheduler:
    """Central coordinator for request admission and batch lifecycle.

    Owns the pending queue and active-batch membership. Runs the step
    loop that drives the inference engine's work.
    """

    def __init__(
        self,
        capacity: KVCapacityView | None = None,
        policy: SchedulingPolicy | None = None,
        max_batch_size: int = 32,
        on_evict=None,
        *,
        kv_manager: KVCapacityView | None = None,
        generation_reserve_blocks: int = 0,
    ) -> None:
        """Initialize the Scheduler.

        Args:
            capacity: The tensor-free KVCapacityView the scheduler consults for
                admission (normally the engine's PagedKVCache, or a delegating
                KVCacheManager). Preferred parameter.
            policy: Scheduling policy for admission decisions.
            max_batch_size: Maximum concurrent sequences in the active batch.
            on_evict: Optional callback invoked with a sequence_id when that
                sequence is evicted, so the caller (worker) can release the
                sequence's physical KV blocks in the engine.
            kv_manager: Backward-compatible alias for ``capacity`` (older call
                sites passed ``kv_manager=KVCacheManager(...)``, which is now a
                KVCapacityView-delegating adapter). If both are given,
                ``capacity`` wins.
            generation_reserve_blocks: Extra physical blocks reserved per admitted
                request as decode headroom. Default 0 reproduces the legacy
                prompt-only admission behavior exactly.
        """
        view = capacity if capacity is not None else kv_manager
        if view is None:
            raise ValueError("Scheduler requires a capacity view (capacity= or kv_manager=)")
        if policy is None:
            raise ValueError("Scheduler requires a scheduling policy")

        self.capacity: KVCapacityView = view
        # Backward-compatible attribute: some call sites / tests read
        # ``scheduler.kv_manager``. It now refers to the same capacity view.
        self.kv_manager: KVCapacityView = view
        self.policy = policy
        self.max_batch_size = max_batch_size
        self.on_evict = on_evict
        self.generation_reserve_blocks = generation_reserve_blocks

        self._pending: deque[Sequence] = deque()
        self._active_batch: list[Sequence] = []
        self._lock = threading.Lock()

    def submit(self, seq: Sequence) -> None:
        """Adds a new sequence to the pending queue. Thread-safe.

        Args:
            seq: Sequence to enqueue for scheduling.
        """
        with self._lock:
            self._pending.append(seq)

    def cancel(self, sequence_id: str) -> bool:
        """Cancel a sequence by id, wherever it currently is in its lifecycle.

        Returns True if a sequence was found and cancelled, False if unknown
        (already gone/completed). Thread-safe.

        Behavior (reuses the existing terminal/eviction wiring — no second
        cancellation path):
          * PENDING (in the pending queue): removed from the queue immediately;
            it never allocated physical KV, but we still invoke on_evict
            defensively (idempotent no-op if nothing was allocated).
          * ACTIVE (in the active batch, prefilling or decoding): marked
            cancelled (→ terminal FINISHED). The normal ``step()`` eviction pass
            then calls on_evict to release its physical KV blocks on the next
            step. It will not be decoded again because it is terminal.
          * Unknown id: no-op, returns False.
        """
        with self._lock:
            # Case 1: pending — remove from the queue.
            for seq in self._pending:
                if seq.id == sequence_id:
                    seq.mark_cancelled()
                    self._pending = deque(s for s in self._pending if s.id != sequence_id)
                    # Defensive physical release (idempotent if nothing allocated).
                    if self.on_evict is not None:
                        self.on_evict(sequence_id)
                    return True
            # Case 2: active — mark terminal; existing evict path releases it.
            for seq in self._active_batch:
                if seq.id == sequence_id:
                    seq.mark_cancelled()
                    return True
            return False

    def step(self) -> list[Sequence]:
        """Executes one scheduling step per design.md §2.2.

        1. Evict completed/failed sequences, releasing their physical KV via
           the ``on_evict`` hook (PagedKVCache.free). No shadow free list.
        2. Admit new sequences from pending queue up to capacity via policy,
           reasoning about the NEW physical block requirement through the
           tensor-free KVCapacityView contract.
        3. Return the current active batch for the Engine to execute.

        Returns:
            List of active sequences for the engine to process this step.
        """
        with self._lock:
            # ── Step 1: Evict finished sequences ──────────────────────────
            evicted: list[Sequence] = []
            remaining: list[Sequence] = []

            for seq in self._active_batch:
                if seq.is_finished():
                    evicted.append(seq)
                else:
                    remaining.append(seq)

            # Release physical KV for evicted sequences BEFORE new admissions so
            # the freed blocks are visible in the capacity view this same step.
            for seq in evicted:
                if self.on_evict is not None:
                    self.on_evict(seq.id)

            self._active_batch = remaining

            # ── Step 2: Admit new sequences from pending ──────────────────
            available_slots = self.max_batch_size - len(self._active_batch)
            if available_slots > 0 and self._pending:
                # Available physical capacity (single source of truth).
                capacity_blocks = self.capacity.free_blocks() + self.capacity.reclaimable_blocks()
                block_size = self.capacity.block_size

                # Ask policy which sequences to admit (integers only).
                pending_list = list(self._pending)
                to_admit = self.policy.select_admissions(
                    pending_list, capacity_blocks, block_size
                )

                # Respect max_batch_size limit
                to_admit = to_admit[:available_slots]

                # Actually admit: check the NEW physical block requirement via
                # the capacity contract. No shadow allocation is performed here;
                # physical allocation happens at prefill in the WorkerLoop.
                #
                # Within a single step the physical free list does NOT shrink as
                # we admit (physical allocation is deferred to prefill), so we
                # track blocks reserved THIS step locally (a plain integer — no
                # tensors) and require each subsequent admission to fit in the
                # remaining capacity. This reproduces the old behavior where the
                # shadow allocator's free count dropped after each admission.
                reserved_this_step = 0
                admitted_ids: set[str] = set()
                for seq in to_admit:
                    req = self.capacity.projected_new_blocks(seq.prompt_tokens)
                    needed = req.new_blocks_required + self.generation_reserve_blocks
                    remaining_capacity = capacity_blocks - reserved_this_step
                    if needed > remaining_capacity:
                        break  # Stop admitting if it won't fit
                    reserved_this_step += needed
                    seq.mark_prefilling()
                    self._active_batch.append(seq)
                    admitted_ids.add(seq.id)

                # Remove admitted sequences from pending queue
                self._pending = deque(
                    s for s in self._pending if s.id not in admitted_ids
                )

            return list(self._active_batch)

    def active_batch_size(self) -> int:
        """Returns the number of sequences currently in the active batch."""
        with self._lock:
            return len(self._active_batch)

    def pending_queue_depth(self) -> int:
        """Returns the number of sequences waiting in the pending queue."""
        with self._lock:
            return len(self._pending)

    def get_active_batch(self) -> list[Sequence]:
        """Returns a copy of the current active batch."""
        with self._lock:
            return list(self._active_batch)
