"""Unit tests for Scheduler — per docs/TESTING.md §2."""

import time

import pytest

from src.kv_cache.manager import KVCacheManager
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SequenceState, SamplingParams
from src.scheduler.scheduler import Scheduler


def make_sequence(seq_id: str, prompt_len: int = 32, max_tokens: int = 64) -> Sequence:
    """Helper to create a test Sequence."""
    return Sequence(
        id=seq_id,
        prompt_tokens=list(range(prompt_len)),
        generated_tokens=[],
        state=SequenceState.PENDING,
        max_tokens=max_tokens,
        sampling_params=SamplingParams(),
        arrival_time=time.time(),
    )


class TestSchedulerAdmission:
    def test_pending_admitted_when_capacity_available(self):
        """A sequence in PENDING is admitted only when can_allocate returns True
        for its estimated page requirement."""
        kv = KVCacheManager(total_pages=100, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8)

        seq = make_sequence("seq-1", prompt_len=32)
        scheduler.submit(seq)

        batch = scheduler.step()
        assert len(batch) == 1
        assert batch[0].id == "seq-1"
        assert batch[0].state == SequenceState.PREFILLING
        assert scheduler.pending_queue_depth() == 0

    def test_multiple_sequences_admitted(self):
        """Multiple pending sequences are admitted in one step when capacity allows."""
        kv = KVCacheManager(total_pages=100, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8)

        for i in range(4):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=16))

        batch = scheduler.step()
        assert len(batch) == 4
        assert scheduler.pending_queue_depth() == 0

    def test_finished_sequence_evicted_and_freed(self):
        """A FINISHED sequence is evicted at the start of the next step()
        and its pages are freed before new admissions are attempted that same step."""
        kv = KVCacheManager(total_pages=10, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=4)

        # Submit and admit seq-1 (needs 2 pages for 32 tokens with block_size=16)
        seq1 = make_sequence("seq-1", prompt_len=32)
        scheduler.submit(seq1)
        batch = scheduler.step()
        assert len(batch) == 1

        # Mark it finished
        batch[0].mark_decoding()
        batch[0].mark_finished()

        # Submit seq-2 — memory was tight, but after evicting seq-1 it should fit
        seq2 = make_sequence("seq-2", prompt_len=16)
        scheduler.submit(seq2)

        # step() should evict seq-1, free its pages, then admit seq-2
        batch = scheduler.step()
        assert len(batch) == 1
        assert batch[0].id == "seq-2"
        # seq-1's pages should be freed
        assert kv.pages_for_sequence("seq-1") == []

    def test_backpressure_does_not_admit_when_full(self):
        """When capacity is exhausted, step() does not admit further sequences
        but does not raise — remaining pending sequences stay in the queue."""
        # Only 4 pages available
        kv = KVCacheManager(total_pages=4, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8)

        # Each sequence needs 2 pages (32 tokens / 16 block_size)
        for i in range(4):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=32))

        batch = scheduler.step()
        # Only 2 should fit (2 pages each, 4 pages total)
        assert len(batch) == 2
        assert scheduler.pending_queue_depth() == 2

        # Call step again — no new admissions since memory is full
        batch = scheduler.step()
        assert len(batch) == 2
        assert scheduler.pending_queue_depth() == 2

    def test_backpressure_admits_after_eviction(self):
        """Queued sequences are admitted after capacity frees up."""
        kv = KVCacheManager(total_pages=4, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8)

        for i in range(4):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=32))

        # First step: admit 2
        batch = scheduler.step()
        assert len(batch) == 2
        assert scheduler.pending_queue_depth() == 2

        # Finish one sequence
        batch[0].mark_decoding()
        batch[0].mark_finished()

        # Next step: evict finished, admit a pending one
        batch = scheduler.step()
        assert len(batch) == 2  # 1 remaining + 1 newly admitted
        assert scheduler.pending_queue_depth() == 1

    def test_failed_sequence_does_not_affect_others(self):
        """A single sequence marked FAILED mid-batch does not affect
        the state of other sequences in the same batch."""
        kv = KVCacheManager(total_pages=100, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8)

        for i in range(3):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=16))

        batch = scheduler.step()
        assert len(batch) == 3

        # Fail one sequence
        batch[1].mark_failed()

        # Next step should evict the failed one, keep the other two
        batch = scheduler.step()
        assert len(batch) == 2
        ids = [s.id for s in batch]
        assert "seq-0" in ids
        assert "seq-2" in ids
        assert "seq-1" not in ids

    def test_max_batch_size_respected(self):
        """Scheduler never admits more sequences than max_batch_size."""
        kv = KVCacheManager(total_pages=1000, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=3)

        for i in range(10):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=16))

        batch = scheduler.step()
        assert len(batch) == 3
        assert scheduler.pending_queue_depth() == 7

    def test_submit_is_fifo_ordered(self):
        """Sequences are admitted in the order they were submitted."""
        kv = KVCacheManager(total_pages=100, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8)

        scheduler.submit(make_sequence("first", prompt_len=16))
        scheduler.submit(make_sequence("second", prompt_len=16))
        scheduler.submit(make_sequence("third", prompt_len=16))

        batch = scheduler.step()
        ids = [s.id for s in batch]
        assert ids == ["first", "second", "third"]

    def test_active_batch_size_and_queue_depth(self):
        """active_batch_size() and pending_queue_depth() report correctly."""
        kv = KVCacheManager(total_pages=100, block_size=16)
        scheduler = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=4)

        assert scheduler.active_batch_size() == 0
        assert scheduler.pending_queue_depth() == 0

        for i in range(6):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=16))

        assert scheduler.pending_queue_depth() == 6

        scheduler.step()
        assert scheduler.active_batch_size() == 4
        assert scheduler.pending_queue_depth() == 2
