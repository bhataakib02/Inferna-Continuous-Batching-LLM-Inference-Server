"""Scheduling policies for admission control.

Implements the SchedulingPolicy protocol and a FIFO default policy
per design.md §2.4. Policies must be pure functions of their inputs
(no hidden state, no I/O, no mutation of the pending list).
"""

from __future__ import annotations

import math
from typing import Protocol

from .request import Sequence


class SchedulingPolicy(Protocol):
    """Protocol for pluggable scheduling policies.

    Implementations must be pure: calling with the same inputs twice
    produces the same output, and the input `pending` list is not mutated.
    """

    def select_admissions(
        self, pending: list[Sequence], capacity_pages: int, block_size: int
    ) -> list[Sequence]:
        """Returns the subset (in order) of `pending` to admit this step,
        respecting capacity_pages.

        Args:
            pending: List of sequences waiting for admission (not mutated).
            capacity_pages: Number of free pages available for allocation.
            block_size: Tokens per page.

        Returns:
            Ordered list of sequences to admit. Total pages needed must
            not exceed capacity_pages.
        """
        ...


class FIFOPolicy:
    """First-In-First-Out scheduling policy.

    Admits sequences in arrival order (i.e., their position in the pending
    list) until the available page capacity would be exceeded. This is the
    correct, honest baseline for Phase 4 comparison — introducing a smarter
    default before benchmarking would undermine the Phase 9 experiment's
    validity (design.md §6).
    """

    def select_admissions(
        self, pending: list[Sequence], capacity_pages: int, block_size: int
    ) -> list[Sequence]:
        """Admits sequences in FIFO order until capacity is exhausted.

        Args:
            pending: List of sequences waiting for admission (not mutated).
            capacity_pages: Number of free pages available for allocation.
            block_size: Tokens per page.

        Returns:
            Ordered list of sequences to admit without exceeding capacity.
        """
        admitted: list[Sequence] = []
        pages_used = 0

        for seq in pending:
            pages_needed = math.ceil(len(seq.prompt_tokens) / block_size)
            if pages_needed == 0:
                pages_needed = 1  # At least one page per sequence

            if pages_used + pages_needed <= capacity_pages:
                admitted.append(seq)
                pages_used += pages_needed
            else:
                # FIFO: stop at first sequence that doesn't fit
                # (don't skip to smaller ones — that would be SJF, not FIFO)
                break

        return admitted



class ShortestJobFirstPolicy:
    """Shortest-Job-First (SJF) scheduling policy — Phase 9 research experiment.

    Admits sequences with the smallest estimated total page requirement first,
    which minimizes average waiting time under the assumption that shorter
    sequences free resources sooner. This is the Phase 9 research policy
    candidate described in design.md §2.4.

    Trade-off: SJF can starve long requests under heavy load. The Phase 9
    experiment measures whether SJF improves p50/p90 latency enough to
    justify the p99 risk for long prompts, compared to FIFO baseline.
    """

    def select_admissions(
        self, pending: list[Sequence], capacity_pages: int, block_size: int
    ) -> list[Sequence]:
        """Admits shortest sequences first until capacity is exhausted.

        Sorts candidates by estimated page requirement (ascending), then
        greedily admits until capacity is exhausted. Unlike FIFO, this
        WILL skip a large sequence to fit a smaller one behind it.

        Args:
            pending: List of sequences waiting for admission (not mutated).
            capacity_pages: Number of free pages available for allocation.
            block_size: Tokens per page.

        Returns:
            Ordered list of sequences to admit without exceeding capacity.
        """
        # Sort by estimated pages needed (smallest first)
        candidates = sorted(
            pending,
            key=lambda seq: math.ceil(len(seq.prompt_tokens) / block_size) or 1,
        )

        admitted: list[Sequence] = []
        pages_used = 0

        for seq in candidates:
            pages_needed = math.ceil(len(seq.prompt_tokens) / block_size)
            if pages_needed == 0:
                pages_needed = 1

            if pages_used + pages_needed <= capacity_pages:
                admitted.append(seq)
                pages_used += pages_needed

        return admitted


class FairnessAwarePolicy:
    """Fairness-aware scheduling policy — prevents long-request starvation.

    Combines SJF benefits with a starvation-prevention mechanism: sequences
    that have been waiting longer than `max_wait_steps` are promoted to
    highest priority regardless of their size. This balances throughput
    optimization (SJF) with fairness (bounded wait time).
    """

    def __init__(self, max_wait_steps: int = 50) -> None:
        self.max_wait_steps = max_wait_steps
        self._step_count = 0

    def select_admissions(
        self, pending: list[Sequence], capacity_pages: int, block_size: int
    ) -> list[Sequence]:
        """Admits sequences with starvation-prevention + SJF for the rest.

        Args:
            pending: List of sequences waiting for admission (not mutated).
            capacity_pages: Number of free pages available for allocation.
            block_size: Tokens per page.

        Returns:
            Ordered list of sequences to admit without exceeding capacity.
        """
        import time

        self._step_count += 1
        now = time.time()

        # Separate starved sequences (waited too long) from normal ones
        starved = []
        normal = []
        for seq in pending:
            wait_time = now - seq.arrival_time
            # Approximate: if waiting > max_wait_steps * 0.01s (10ms per step)
            if wait_time > self.max_wait_steps * 0.01:
                starved.append(seq)
            else:
                normal.append(seq)

        # Starved sequences get priority (FIFO among themselves)
        # Normal sequences sorted by size (SJF)
        normal_sorted = sorted(
            normal,
            key=lambda seq: math.ceil(len(seq.prompt_tokens) / block_size) or 1,
        )

        # Admit starved first, then SJF for the rest
        candidates = starved + normal_sorted
        admitted: list[Sequence] = []
        pages_used = 0

        for seq in candidates:
            pages_needed = math.ceil(len(seq.prompt_tokens) / block_size)
            if pages_needed == 0:
                pages_needed = 1

            if pages_used + pages_needed <= capacity_pages:
                admitted.append(seq)
                pages_used += pages_needed

        return admitted
