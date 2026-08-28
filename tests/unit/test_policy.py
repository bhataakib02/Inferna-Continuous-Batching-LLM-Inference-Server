"""Unit tests for SchedulingPolicy — per docs/TESTING.md §2."""

import copy
import math
import time

import pytest

from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SequenceState, SamplingParams


def make_sequence(seq_id: str, prompt_len: int = 32) -> Sequence:
    """Helper to create a test Sequence."""
    return Sequence(
        id=seq_id,
        prompt_tokens=list(range(prompt_len)),
        generated_tokens=[],
        state=SequenceState.PENDING,
        max_tokens=64,
        sampling_params=SamplingParams(),
        arrival_time=time.time(),
    )


class TestFIFOPolicy:
    def test_admits_in_arrival_order(self):
        """FIFOPolicy.select_admissions admits in arrival order."""
        policy = FIFOPolicy()
        pending = [
            make_sequence("first", prompt_len=16),
            make_sequence("second", prompt_len=16),
            make_sequence("third", prompt_len=16),
        ]

        # Enough capacity for all (each needs 1 page at block_size=16)
        admitted = policy.select_admissions(pending, capacity_pages=10, block_size=16)
        assert [s.id for s in admitted] == ["first", "second", "third"]

    def test_never_exceeds_capacity(self):
        """FIFOPolicy never admits more sequences than capacity_pages allows."""
        policy = FIFOPolicy()
        # Each sequence needs 2 pages (32 tokens / 16 block_size)
        pending = [make_sequence(f"seq-{i}", prompt_len=32) for i in range(10)]

        # Only 5 pages available — can fit 2 sequences (2 pages each) with 1 page left
        admitted = policy.select_admissions(pending, capacity_pages=5, block_size=16)
        total_pages = sum(
            math.ceil(len(s.prompt_tokens) / 16) for s in admitted
        )
        assert total_pages <= 5
        assert len(admitted) == 2

    def test_stops_at_first_that_doesnt_fit(self):
        """FIFO stops at the first sequence that doesn't fit (no skipping)."""
        policy = FIFOPolicy()
        pending = [
            make_sequence("big", prompt_len=64),    # needs 4 pages
            make_sequence("small", prompt_len=16),  # needs 1 page
        ]

        # Only 3 pages — big doesn't fit, so small is NOT admitted either (FIFO, no skipping)
        admitted = policy.select_admissions(pending, capacity_pages=3, block_size=16)
        assert len(admitted) == 0

    def test_admits_none_when_zero_capacity(self):
        """With zero capacity, no sequences are admitted."""
        policy = FIFOPolicy()
        pending = [make_sequence(f"seq-{i}", prompt_len=16) for i in range(5)]

        admitted = policy.select_admissions(pending, capacity_pages=0, block_size=16)
        assert admitted == []

    def test_admits_none_when_pending_empty(self):
        """With empty pending list, returns empty list."""
        policy = FIFOPolicy()
        admitted = policy.select_admissions([], capacity_pages=100, block_size=16)
        assert admitted == []

    def test_pure_function_no_mutation(self):
        """SchedulingPolicy implementations are pure: calling with the same
        inputs twice produces the same output, and the input pending list
        is not mutated."""
        policy = FIFOPolicy()
        pending = [
            make_sequence("seq-0", prompt_len=16),
            make_sequence("seq-1", prompt_len=16),
            make_sequence("seq-2", prompt_len=32),
        ]

        # Deep copy to check for mutation
        pending_copy = copy.deepcopy(pending)
        original_len = len(pending)

        result1 = policy.select_admissions(pending, capacity_pages=5, block_size=16)
        result2 = policy.select_admissions(pending, capacity_pages=5, block_size=16)

        # Same result both times (deterministic)
        assert [s.id for s in result1] == [s.id for s in result2]

        # Pending list not mutated
        assert len(pending) == original_len
        for orig, current in zip(pending_copy, pending):
            assert orig.id == current.id
            assert orig.prompt_tokens == current.prompt_tokens
            assert orig.state == current.state

    def test_exact_capacity_fit(self):
        """When sequences exactly fill capacity, all are admitted."""
        policy = FIFOPolicy()
        # 3 sequences, each 1 page (16 tokens)
        pending = [make_sequence(f"seq-{i}", prompt_len=16) for i in range(3)]

        admitted = policy.select_admissions(pending, capacity_pages=3, block_size=16)
        assert len(admitted) == 3

    def test_varying_prompt_sizes(self):
        """Correctly handles sequences with different page requirements."""
        policy = FIFOPolicy()
        pending = [
            make_sequence("small", prompt_len=8),   # 1 page
            make_sequence("medium", prompt_len=32), # 2 pages
            make_sequence("large", prompt_len=48),  # 3 pages
        ]

        # 4 pages available — fits small (1) + medium (2) = 3, large would need 3 more
        admitted = policy.select_admissions(pending, capacity_pages=4, block_size=16)
        assert [s.id for s in admitted] == ["small", "medium"]



class TestShortestJobFirstPolicy:
    """Tests for the Phase 9 SJF scheduling policy."""

    def test_admits_shortest_first(self):
        """SJF admits shorter sequences before longer ones."""
        from src.scheduler.policy import ShortestJobFirstPolicy

        policy = ShortestJobFirstPolicy()
        pending = [
            make_sequence("large", prompt_len=64),   # 4 pages
            make_sequence("small", prompt_len=16),   # 1 page
            make_sequence("medium", prompt_len=32),  # 2 pages
        ]

        admitted = policy.select_admissions(pending, capacity_pages=10, block_size=16)
        ids = [s.id for s in admitted]
        # Small (1 page) should come before medium (2) before large (4)
        assert ids.index("small") < ids.index("medium")
        assert ids.index("medium") < ids.index("large")

    def test_skips_large_to_fit_small(self):
        """Unlike FIFO, SJF will skip a large sequence to fit a smaller one."""
        from src.scheduler.policy import ShortestJobFirstPolicy

        policy = ShortestJobFirstPolicy()
        pending = [
            make_sequence("big", prompt_len=64),    # 4 pages
            make_sequence("small", prompt_len=16),  # 1 page
        ]

        # Only 2 pages available — big doesn't fit but small does
        admitted = policy.select_admissions(pending, capacity_pages=2, block_size=16)
        assert len(admitted) == 1
        assert admitted[0].id == "small"

    def test_never_exceeds_capacity(self):
        """SJF never exceeds capacity."""
        from src.scheduler.policy import ShortestJobFirstPolicy
        import math

        policy = ShortestJobFirstPolicy()
        pending = [make_sequence(f"seq-{i}", prompt_len=32) for i in range(10)]

        admitted = policy.select_admissions(pending, capacity_pages=5, block_size=16)
        total_pages = sum(math.ceil(len(s.prompt_tokens) / 16) for s in admitted)
        assert total_pages <= 5

    def test_pure_function(self):
        """SJF is a pure function — no mutation."""
        from src.scheduler.policy import ShortestJobFirstPolicy

        policy = ShortestJobFirstPolicy()
        pending = [
            make_sequence("a", prompt_len=32),
            make_sequence("b", prompt_len=16),
        ]
        original_order = [s.id for s in pending]

        policy.select_admissions(pending, capacity_pages=10, block_size=16)
        # Input list not mutated
        assert [s.id for s in pending] == original_order


class TestFairnessAwarePolicy:
    """Tests for the fairness-aware scheduling policy."""

    def test_promotes_starved_sequences(self):
        """Sequences waiting too long get priority over shorter newcomers."""
        from src.scheduler.policy import FairnessAwarePolicy

        policy = FairnessAwarePolicy(max_wait_steps=1)
        # Simulate a sequence that arrived 10 seconds ago (starved)
        old_seq = make_sequence("old", prompt_len=64)
        old_seq.arrival_time = time.time() - 10.0

        # Fresh sequence that's shorter
        new_seq = make_sequence("new", prompt_len=16)
        new_seq.arrival_time = time.time()

        pending = [new_seq, old_seq]
        admitted = policy.select_admissions(pending, capacity_pages=10, block_size=16)

        # Old (starved) should be admitted first despite being larger
        assert admitted[0].id == "old"
