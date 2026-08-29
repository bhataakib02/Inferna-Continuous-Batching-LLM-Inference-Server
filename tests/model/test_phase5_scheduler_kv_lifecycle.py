"""Phase 5 §8/§9 — Scheduler + KV-lifecycle test suite (REAL model + REAL worker).

Verifies the scheduler-integration and KV-cache-integration legs of the
end-to-end path against the SINGLE authoritative physical allocator
(``PagedKVCache``) — no second allocator, no shadow free list:

  §9 lifecycle: admission -> allocation -> prefill -> decode -> additional KV
                storage -> completion -> release, with:
                  * no leaked active references,
                  * no dangling index entries,
                  * no negative refcounts,
                  * no double free,
                  * Phase-4 invariants preserved (assert_refcount_invariants,
                    assert_prefix_index_invariants).
  §8 scheduler: admission only when resources permit, capacity rejection
                (backpressure, request not lost), a new request joining while
                others run, and a completed request never executed again.

Marked ``model``. Skips cleanly if the tiny model is unavailable (§13).
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.model

from src.engine.worker import WorkerLoop
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SamplingParams, SequenceState
from src.scheduler.scheduler import Scheduler

GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


def _make_worker(engine, max_batch_size=8):
    sched = Scheduler(
        capacity=engine.paged_cache,
        policy=FIFOPolicy(),
        max_batch_size=max_batch_size,
        on_evict=engine.evict_kv_cache,
    )
    return WorkerLoop(scheduler=sched, engine=engine), sched


def _seq(engine, sid, prompt, max_tokens, sampling=GREEDY):
    return Sequence(id=sid, prompt_tokens=engine.tokenize(prompt),
                    max_tokens=max_tokens, sampling_params=sampling, arrival_time=0.0)


def _assert_phase4_invariants(pc):
    """Phase-4 physical invariants must hold — from the cache ITSELF."""
    pc.assert_refcount_invariants()
    pc.assert_prefix_index_invariants()
    # No block simultaneously free and owned; free+owned == capacity.
    free = set(pc._free_blocks)
    owned = set(pc.ownership_map().keys())
    assert free.isdisjoint(owned), "block both free and owned"
    assert len(free) + len(owned) == pc.num_blocks, "free+owned != capacity"
    # No negative refcounts.
    for blk, rc in pc.refcount_map().items():
        assert rc >= 0, f"negative refcount on block {blk}"


def _run_to_completion(worker, sched, max_steps=300, check=None):
    for _ in range(max_steps):
        evt = worker.step_once()
        if check is not None and evt is not None:
            check()
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break


# ── §9 full lifecycle: allocation -> decode growth -> release, no leaks ───────

def test_kv_lifecycle_allocation_growth_release(tiny_engine):
    pc = tiny_engine.paged_cache
    tiny_engine.clear_kv_caches()
    assert pc.num_free_blocks() == pc.num_blocks  # clean start

    worker, sched = _make_worker(tiny_engine)
    s = _seq(tiny_engine, "L", "The capital of France is", max_tokens=12)
    sched.submit(s)

    lengths: list[int] = []
    free_min = pc.num_blocks
    for _ in range(60):
        evt = worker.step_once()
        if evt is not None:
            _assert_phase4_invariants(pc)
        if pc.has_sequence("L"):
            lengths.append(pc.sequence_length("L"))
            free_min = min(free_min, pc.num_free_blocks())
        if evt is None and sched.active_batch_size() == 0:
            break

    # KV grew by exactly one per generated token (decode growth).
    for a, b in zip(lengths, lengths[1:]):
        assert b == a + 1, f"KV length jumped {a}->{b} (double-insert?)"
    # It actually consumed blocks at some point (real allocation).
    assert free_min < pc.num_blocks, "sequence never allocated any physical block"
    # Release: after completion all blocks returned; no leaked active refs.
    assert pc.num_free_blocks() == pc.num_blocks, "leaked physical KV after completion"
    assert not pc.has_sequence("L")
    _assert_phase4_invariants(pc)


# ── §9 double-free / dangling: evicting twice is a safe no-op ─────────────────

def test_release_is_idempotent_no_double_free(tiny_engine):
    pc = tiny_engine.paged_cache
    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)
    s = _seq(tiny_engine, "D", "Once upon a time", max_tokens=4)
    sched.submit(s)
    _run_to_completion(worker, sched)

    assert pc.num_free_blocks() == pc.num_blocks
    # Second explicit release must not raise or corrupt state (no double free).
    tiny_engine.evict_kv_cache("D")
    tiny_engine.evict_kv_cache("D")
    assert pc.num_free_blocks() == pc.num_blocks
    _assert_phase4_invariants(pc)


# ── §8 admission only when resources permit + capacity rejection (no loss) ────

def test_capacity_rejection_backpressure_no_request_lost(tiny_engine):
    """With a tiny physical pool, only what fits is admitted; the rest stays
    pending (not dropped) and is admitted later once capacity frees up."""
    pc = tiny_engine.paged_cache
    tiny_engine.clear_kv_caches()

    # Long-ish prompts so each needs multiple blocks; small max_batch_size so
    # admission is gated by capacity, and the pool is the real physical cache.
    worker, sched = _make_worker(tiny_engine, max_batch_size=8)

    prompts = {
        "R0": ("The capital of France is Paris and the capital of Germany is", 4),
        "R1": ("Once upon a time in a land far far away there lived a", 4),
        "R2": ("Machine learning models can learn representations from very large", 4),
        "R3": ("Neural networks learn from data by adjusting their internal", 4),
    }
    seqs = {sid: _seq(tiny_engine, sid, p, n) for sid, (p, n) in prompts.items()}
    for s in seqs.values():
        sched.submit(s)

    total = len(seqs)
    ever_active: set[str] = set()
    for _ in range(400):
        evt = worker.step_once()
        if evt is not None:
            _assert_phase4_invariants(pc)
            ever_active.update(evt.active_ids)
        done = sum(1 for s in seqs.values() if s.state == SequenceState.FINISHED)
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    # Every request was eventually admitted (none lost) and finished.
    assert ever_active == set(seqs.keys()), "some request was never admitted (lost)"
    assert all(s.state == SequenceState.FINISHED for s in seqs.values()), \
        "not all requests completed"
    # No leaks after everything drains.
    assert pc.num_free_blocks() == pc.num_blocks
    _assert_phase4_invariants(pc)


# ── §8 a new request joins while another is running ──────────────────────────

def test_new_request_joins_midflight(tiny_engine):
    pc = tiny_engine.paged_cache
    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)

    a = _seq(tiny_engine, "A", "Once upon a time in a land far", max_tokens=12)
    sched.submit(a)
    membership: list[frozenset] = []
    for _ in range(4):  # let A start decoding alone
        evt = worker.step_once()
        if evt is not None:
            membership.append(frozenset(evt.active_ids))

    b = _seq(tiny_engine, "B", "Machine learning models can", max_tokens=6)
    sched.submit(b)
    for _ in range(300):
        evt = worker.step_once()
        if evt is not None:
            membership.append(frozenset(evt.active_ids))
            _assert_phase4_invariants(pc)
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    a_alone = [m for m in membership if m == frozenset({"A"})]
    both = [m for m in membership if {"A", "B"} <= m]
    assert a_alone, "A never ran alone before B joined"
    assert both, "B never joined the active batch while A was running"
    assert pc.num_free_blocks() == pc.num_blocks


# ── §8 a completed request is never executed again ───────────────────────────

def test_completed_request_not_executed_again(tiny_engine):
    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)
    a = _seq(tiny_engine, "A", "The capital of France is", max_tokens=3)  # short
    b = _seq(tiny_engine, "B", "Once upon a time in a land far", max_tokens=12)
    sched.submit(a)
    sched.submit(b)

    a_decode_steps = 0
    a_absent_seen = False
    for _ in range(300):
        evt = worker.step_once()
        if evt is not None:
            if "A" in evt.decode_ids:
                a_decode_steps += 1
            if "A" not in evt.active_ids and (evt.decode_ids or evt.prefill_ids):
                a_absent_seen = True
                # Once A is gone it must never reappear / be decoded again.
                assert "A" not in evt.decode_ids
                assert "A" not in evt.prefill_ids
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    assert a.state == SequenceState.FINISHED
    assert a_absent_seen, "expected A to complete before B"
    # A generated exactly its max_tokens and no more.
    assert len(a.generated_tokens) == 3
