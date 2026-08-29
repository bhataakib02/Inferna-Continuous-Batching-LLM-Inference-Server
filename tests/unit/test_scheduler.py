"""Unit tests for Scheduler — per docs/TESTING.md §2.

Phase 4 Step 4A-pre (allocator reconciliation) update
-----------------------------------------------------
The Scheduler now depends on the tensor-free ``KVCapacityView`` contract, and
there is exactly ONE physical free list (owned by ``PagedKVCache``). The
Scheduler performs NO shadow allocation: physical blocks are allocated at the
prefill site (WorkerLoop → InferenceEngine → PagedKVCache), which these tests
simulate by allocating physical blocks for admitted (PREFILLING) sequences right
after ``step()`` — exactly as the worker would. Capacity therefore reflects
physical reality across steps, without a second allocator.

Two of these tests previously asserted behavior that only held because the
Scheduler drove an independent accounting free list. They are updated to the new
ownership model (documented inline), NOT weakened: they still assert the same
observable admission/backpressure behavior, now measured against the single
physical free list.
"""

import time

import pytest

torch = pytest.importorskip("torch")

from src.kv_cache.paged_cache import PagedKVCache
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SequenceState, SamplingParams
from src.scheduler.scheduler import Scheduler


def make_cache(total_pages: int, block_size: int = 16) -> PagedKVCache:
    """A real physical PagedKVCache serving as the single capacity view."""
    return PagedKVCache(
        num_layers=1,
        num_blocks=total_pages,
        block_size=block_size,
        num_heads=1,
        head_dim=4,
    )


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


def prefill_admitted(cache: PagedKVCache, batch, block_size: int = 16) -> None:
    """Simulate the WorkerLoop prefill physical-allocation site: for each newly
    admitted (PREFILLING) sequence, allocate its prompt's physical blocks in the
    single physical cache and advance it to DECODING. This is what makes the
    capacity view reflect reality across steps — the Scheduler itself never
    allocates."""
    import math
    for seq in batch:
        if seq.state == SequenceState.PREFILLING and not cache.has_sequence(seq.id):
            n = math.ceil(len(seq.prompt_tokens) / block_size) or 1
            cache.allocate(seq.id, n)
            seq.mark_decoding()


class TestSchedulerAdmission:
    def test_pending_admitted_when_capacity_available(self):
        """A sequence in PENDING is admitted only when the capacity view can
        admit its projected NEW physical block requirement."""
        cache = make_cache(total_pages=100)
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=8)

        seq = make_sequence("seq-1", prompt_len=32)
        scheduler.submit(seq)

        batch = scheduler.step()
        assert len(batch) == 1
        assert batch[0].id == "seq-1"
        assert batch[0].state == SequenceState.PREFILLING
        assert scheduler.pending_queue_depth() == 0

    def test_multiple_sequences_admitted(self):
        """Multiple pending sequences are admitted in one step when capacity allows."""
        cache = make_cache(total_pages=100)
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=8)

        for i in range(4):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=16))

        batch = scheduler.step()
        assert len(batch) == 4
        assert scheduler.pending_queue_depth() == 0

    def test_finished_sequence_evicted_and_freed(self):
        """A FINISHED sequence is evicted at the start of the next step() and its
        physical blocks are freed (via on_evict) before new admissions that same
        step."""
        cache = make_cache(total_pages=10)
        # on_evict releases the physical KV (as the engine's evict_kv_cache does).
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=4,
                              on_evict=cache.free)

        seq1 = make_sequence("seq-1", prompt_len=32)  # needs 2 blocks
        scheduler.submit(seq1)
        batch = scheduler.step()
        assert len(batch) == 1
        prefill_admitted(cache, batch)  # physically allocate seq-1's blocks
        assert cache.has_sequence("seq-1")

        # Mark it finished
        batch[0].mark_finished()

        seq2 = make_sequence("seq-2", prompt_len=16)
        scheduler.submit(seq2)

        # step() evicts seq-1 (frees physical blocks), then admits seq-2.
        batch = scheduler.step()
        assert len(batch) == 1
        assert batch[0].id == "seq-2"
        # seq-1's physical blocks were released.
        assert not cache.has_sequence("seq-1")
        assert cache.blocks_for_sequence("seq-1") == []

    def test_backpressure_does_not_admit_when_full(self):
        """When physical capacity is exhausted, step() does not admit further
        sequences (no raise); remaining pending sequences stay queued.

        Ownership-model note: capacity is now the single physical free list. We
        simulate the prefill allocation of admitted sequences so the physical
        cache reflects them across steps — the Scheduler no longer keeps a shadow
        free list, so without prefill the blocks would not be consumed. This
        tests the SAME observable backpressure behavior against real capacity."""
        cache = make_cache(total_pages=4)  # 4 physical blocks
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=8)

        # Each sequence needs 2 blocks (32 tokens / 16 block_size)
        for i in range(4):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=32))

        batch = scheduler.step()
        assert len(batch) == 2  # only 2 fit in 4 blocks (2 each)
        assert scheduler.pending_queue_depth() == 2
        prefill_admitted(cache, batch)  # consume the 4 physical blocks
        assert cache.free_blocks() == 0

        # Next step: capacity full → no new admissions, no raise.
        batch = scheduler.step()
        assert len(batch) == 2
        assert scheduler.pending_queue_depth() == 2

    def test_backpressure_admits_after_eviction(self):
        """Queued sequences are admitted after physical capacity frees up."""
        cache = make_cache(total_pages=4)
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=8,
                              on_evict=cache.free)

        for i in range(4):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=32))  # 2 blocks each

        # First step: admit 2 (4 blocks), then prefill to consume them.
        batch = scheduler.step()
        assert len(batch) == 2
        assert scheduler.pending_queue_depth() == 2
        prefill_admitted(cache, batch)
        assert cache.free_blocks() == 0

        # Finish one sequence (frees 2 blocks on next step's eviction pass).
        batch[0].mark_finished()

        # Next step: evict finished (free 2 blocks), admit one pending (2 blocks).
        batch = scheduler.step()
        assert len(batch) == 2  # 1 survivor + 1 newly admitted
        assert scheduler.pending_queue_depth() == 1
        prefill_admitted(cache, batch)

    def test_failed_sequence_does_not_affect_others(self):
        """A single sequence marked FAILED mid-batch does not affect the state of
        other sequences in the same batch."""
        cache = make_cache(total_pages=100)
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=8,
                              on_evict=cache.free)

        for i in range(3):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=16))

        batch = scheduler.step()
        assert len(batch) == 3
        prefill_admitted(cache, batch)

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
        cache = make_cache(total_pages=1000)
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=3)

        for i in range(10):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=16))

        batch = scheduler.step()
        assert len(batch) == 3
        assert scheduler.pending_queue_depth() == 7

    def test_submit_is_fifo_ordered(self):
        """Sequences are admitted in the order they were submitted."""
        cache = make_cache(total_pages=100)
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=8)

        scheduler.submit(make_sequence("first", prompt_len=16))
        scheduler.submit(make_sequence("second", prompt_len=16))
        scheduler.submit(make_sequence("third", prompt_len=16))

        batch = scheduler.step()
        ids = [s.id for s in batch]
        assert ids == ["first", "second", "third"]

    def test_active_batch_size_and_queue_depth(self):
        """active_batch_size() and pending_queue_depth() report correctly."""
        cache = make_cache(total_pages=100)
        scheduler = Scheduler(capacity=cache, policy=FIFOPolicy(), max_batch_size=4)

        assert scheduler.active_batch_size() == 0
        assert scheduler.pending_queue_depth() == 0

        for i in range(6):
            scheduler.submit(make_sequence(f"seq-{i}", prompt_len=16))

        assert scheduler.pending_queue_depth() == 6

        scheduler.step()
        assert scheduler.active_batch_size() == 4
        assert scheduler.pending_queue_depth() == 2

    def test_kv_manager_backward_compat_alias(self):
        """Legacy call sites passing kv_manager= still work; scheduler.kv_manager
        refers to the same capacity view."""
        cache = make_cache(total_pages=100)
        scheduler = Scheduler(kv_manager=cache, policy=FIFOPolicy(), max_batch_size=4)
        assert scheduler.capacity is cache
        assert scheduler.kv_manager is cache
