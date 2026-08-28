"""Scheduler — admission control, batch composition, and step loop.

Implements design.md §2.2: the step loop that evicts finished sequences,
admits new ones via the pluggable policy, and returns the active batch.

Cross-module contract (functions.md §9): Scheduler.step() is the ONLY
place that calls KVCacheManager.allocate/free — no other module touches
the page table directly.
"""

from __future__ import annotations

import threading
from collections import deque

from ..kv_cache.manager import KVCacheManager
from .policy import SchedulingPolicy
from .request import Sequence, SequenceState


class Scheduler:
    """Central coordinator for request admission and batch lifecycle.

    Owns the pending queue and active-batch membership. Runs the step
    loop that drives the inference engine's work.
    """

    def __init__(
        self,
        kv_manager: KVCacheManager,
        policy: SchedulingPolicy,
        max_batch_size: int,
        on_evict=None,
    ) -> None:
        """Initialize the Scheduler.

        Args:
            kv_manager: KV-Cache Manager for capacity checks and allocation.
            policy: Scheduling policy for admission decisions.
            max_batch_size: Maximum concurrent sequences in the active batch.
            on_evict: Optional callback invoked with a sequence_id when that
                sequence is evicted, so the caller (worker) can release the
                sequence's physical KV blocks in the engine. The scheduler's
                own metadata page accounting is always released regardless.
        """
        self.kv_manager = kv_manager
        self.policy = policy
        self.max_batch_size = max_batch_size
        self.on_evict = on_evict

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

    def step(self) -> list[Sequence]:
        """Executes one scheduling step per design.md §2.2.

        1. Evict completed/failed sequences, freeing their pages.
        2. Admit new sequences from pending queue up to capacity via policy.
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

            # Free pages for evicted sequences BEFORE attempting new admissions
            for seq in evicted:
                self.kv_manager.free(seq.id)
                if self.on_evict is not None:
                    self.on_evict(seq.id)

            self._active_batch = remaining

            # ── Step 2: Admit new sequences from pending ──────────────────
            available_slots = self.max_batch_size - len(self._active_batch)
            if available_slots > 0 and self._pending:
                # Query available capacity
                capacity_pages = self.kv_manager.num_free_pages()

                # Ask policy which sequences to admit
                pending_list = list(self._pending)
                to_admit = self.policy.select_admissions(
                    pending_list, capacity_pages, self.kv_manager.block_size
                )

                # Respect max_batch_size limit
                to_admit = to_admit[:available_slots]

                # Actually admit them: allocate pages and move to active batch
                admitted_ids: set[str] = set()
                for seq in to_admit:
                    pages_needed = seq.estimated_pages_needed(self.kv_manager.block_size)
                    if pages_needed == 0:
                        pages_needed = 1

                    # Double-check capacity (policy may have been optimistic)
                    if not self.kv_manager.can_allocate(pages_needed):
                        break  # Stop admitting if we can't allocate

                    self.kv_manager.allocate(seq.id, pages_needed)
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
