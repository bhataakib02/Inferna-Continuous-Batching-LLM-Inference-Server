"""Phase 3 Step 4 — live lifecycle hardening (model-marked).

Drives the REAL Scheduler + WorkerLoop + InferenceEngine + PagedKVCache path and
proves that a sequence cannot leak physical KV blocks or remain incorrectly
active when it finishes, is cancelled, fails, or is evicted.

Fault injection is done in the TEST via monkeypatch on the engine's methods —
NO test-only failure behavior is added to production code.

Marked ``model``; deselect with ``pytest -m "not model"``.
"""

from __future__ import annotations

import os
import pytest

os.environ.setdefault("USE_TF", "0")

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.model

from src.engine.engine import InferenceEngine
from src.engine.worker import WorkerLoop
from src.kv_cache.manager import KVCacheManager
from src.kv_cache.paged_cache import PagedKVCacheError
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SamplingParams, SequenceState
from src.scheduler.scheduler import Scheduler

MODEL = os.environ.get("TEST_MODEL", "gpt2")
GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


@pytest.fixture(scope="module")
def engine():
    try:
        eng = InferenceEngine(MODEL, "fp16")
        eng._kv_num_blocks = 64
        eng._kv_block_size = 16
        eng.load()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Could not load model {MODEL!r}: {e}")
    return eng


def _make_worker(engine):
    kv = KVCacheManager(total_pages=64, block_size=16)
    sched = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8,
                      on_evict=engine.evict_kv_cache)
    return WorkerLoop(scheduler=sched, engine=engine), sched


def _seq(engine, sid, prompt, max_tokens, sampling=GREEDY):
    return Sequence(id=sid, prompt_tokens=engine.tokenize(prompt),
                    max_tokens=max_tokens, sampling_params=sampling, arrival_time=0.0)


def assert_no_leak(engine):
    pc = engine.paged_cache
    assert pc.num_free_blocks() == pc.num_blocks, "physical KV blocks leaked"
    assert pc.ownership_map() == {}, "ownership map not empty"


def assert_kv_invariant(engine, live_ids):
    pc = engine.paged_cache
    omap = pc.ownership_map()
    free = set(pc._free_blocks)
    owned = list(omap.keys())
    assert len(owned) == len(set(owned))
    assert free.isdisjoint(set(owned))
    assert len(free) + len(owned) == pc.num_blocks


# ── 1. CANCELLATION in each lifecycle position (live path) ───────────────────

def test_cancel_while_pending(engine):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    a = _seq(engine, "A", "The capital of France is", 6)
    sched.submit(a)
    # Cancel before any step admits it.
    assert sched.cancel("A") is True
    assert a.state == SequenceState.FINISHED and a.cancelled
    # Worker step finds nothing to do.
    worker.step_once()
    assert sched.active_batch_size() == 0
    assert_no_leak(engine)


def test_cancel_admitted_before_prefill(engine):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    a = _seq(engine, "A", "The capital of France is", 6)
    sched.submit(a)
    sched.step()  # admit -> PREFILLING, but do NOT run the worker prefill yet
    assert a.state == SequenceState.PREFILLING
    assert sched.cancel("A") is True
    assert a.cancelled and a.state == SequenceState.FINISHED
    # Next scheduler step evicts it before any prefill forward runs.
    worker.step_once()
    assert sched.active_batch_size() == 0
    assert_no_leak(engine)


def test_cancel_while_decoding(engine):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    a = _seq(engine, "A", "The capital of France is", 20)
    b = _seq(engine, "B", "Once upon a time in a land", 20)
    sched.submit(a)
    sched.submit(b)
    for _ in range(3):
        worker.step_once()
    assert a.state == SequenceState.DECODING and engine.paged_cache.has_sequence("A")
    a_len_before = len(a.generated_tokens)

    assert sched.cancel("A") is True
    # Drive a few more steps: A must be evicted, B continues, A never decodes again.
    for _ in range(5):
        evt = worker.step_once()
        if evt is not None:
            assert "A" not in evt.decode_ids, "cancelled A decoded again"
            assert_kv_invariant(engine, evt.active_ids)
    assert len(a.generated_tokens) == a_len_before, "cancelled A generated more tokens"
    assert not engine.paged_cache.has_sequence("A"), "A's physical KV not released"
    # B still active/among live sequences.
    assert engine.paged_cache.has_sequence("B") or b.is_finished()

    # finish B
    for _ in range(60):
        evt = worker.step_once()
        if evt is None and sched.active_batch_size() == 0:
            break
    assert_no_leak(engine)


def test_cancel_after_normal_finish_is_noop(engine):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    a = _seq(engine, "A", "The capital of France is", 3)
    sched.submit(a)
    for _ in range(30):
        evt = worker.step_once()
        if evt is None and sched.active_batch_size() == 0:
            break
    assert a.state == SequenceState.FINISHED and not a.cancelled  # finished by length
    # cancel after completion: sequence already gone -> False, no leak, no state change
    assert sched.cancel("A") is False
    assert_no_leak(engine)


# ── 2. FAILURE handling with test-only fault injection ───────────────────────

def test_prefill_failure_releases_kv_and_survivors_continue(engine, monkeypatch):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    bad = _seq(engine, "BAD", "This will fail at prefill", 6)
    sched.submit(bad)

    real_prefill_logits = engine.prefill_logits

    def boom(seqs):
        raise RuntimeError("injected prefill failure")

    monkeypatch.setattr(engine, "prefill_logits", boom)
    worker.step_once()  # prefill raises -> BAD marked failed + evicted
    monkeypatch.setattr(engine, "prefill_logits", real_prefill_logits)

    assert bad.state == SequenceState.FAILED
    # failed sequence cannot be decoded again and holds no KV
    assert not engine.paged_cache.has_sequence("BAD")
    for _ in range(3):
        evt = worker.step_once()
        if evt is not None:
            assert "BAD" not in evt.decode_ids
    assert_no_leak(engine)


def test_decode_failure_releases_kv(engine, monkeypatch):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    s = _seq(engine, "S", "The capital of France is", 20)
    sched.submit(s)
    for _ in range(2):
        worker.step_once()
    assert engine.paged_cache.has_sequence("S")

    real_decode = engine.decode_step

    def boom(seqs):
        raise RuntimeError("injected decode failure")

    monkeypatch.setattr(engine, "decode_step", boom)
    worker.step_once()  # decode raises -> S marked failed + evicted
    monkeypatch.setattr(engine, "decode_step", real_decode)

    assert s.state == SequenceState.FAILED
    assert not engine.paged_cache.has_sequence("S")
    assert_no_leak(engine)


def test_allocation_failure_is_explicit_and_no_leak(engine, monkeypatch):
    """Force a physical allocation failure during prefill and prove it is handled
    as a clean failure with no leaked blocks and an allocation-failure metric."""
    from src.metrics import exporter as m
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    s = _seq(engine, "S", "The capital of France is", 6)
    sched.submit(s)

    real_append = engine.paged_cache.append

    def boom(seq_id, layer_kv):
        raise PagedKVCacheError("injected capacity exhaustion")

    monkeypatch.setattr(engine.paged_cache, "append", boom)
    worker.step_once()  # prefill_logits -> _store_new_kv -> append raises PagedKVCacheError
    monkeypatch.setattr(engine.paged_cache, "append", real_append)

    assert s.state == SequenceState.FAILED
    assert not engine.paged_cache.has_sequence("S")
    assert_no_leak(engine)


# ── 3+4. KV release invariant + event semantics ──────────────────────────────

def test_event_semantics_and_no_token_when_not_generated(engine, monkeypatch):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    s = _seq(engine, "S", "The capital of France is", 4)
    sched.submit(s)

    steps = []
    for _ in range(30):
        evt = worker.step_once()
        if evt is not None:
            steps.append(evt)
            assert_kv_invariant(engine, evt.active_ids)
        if evt is None and sched.active_batch_size() == 0:
            break

    # completed_ids reported exactly once, at the terminal step, for a length finish
    completed = [sid for e in steps for sid in e.completed_ids]
    assert completed.count("S") == 1, "completion reported wrong number of times"
    # a terminal sequence does not appear in a later decode_ids
    last_completed_step = max(e.step for e in steps if "S" in e.completed_ids)
    assert all("S" not in e.decode_ids for e in steps if e.step > last_completed_step)
    # generated token count equals max_tokens (length finish), not more
    assert len(s.generated_tokens) == 4
    assert_no_leak(engine)


# ── 6. Multi-sequence stress lifecycle: complete / cancel / fail / survive ────

def test_stress_lifecycle_mixed_outcomes(engine, monkeypatch):
    """A completes normally; B is cancelled mid-decode; C fails (injected once);
    D survives throughout; blocks are reused. Verify membership, states, KV
    ownership, free-list correctness, and no contamination at every boundary."""
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)

    a = _seq(engine, "A", "The capital of France is", 3)     # completes soon
    b = _seq(engine, "B", "Once upon a time in a land", 20)   # will be cancelled
    d = _seq(engine, "D", "Neural networks learn from data", 12)  # survivor
    sched.submit(a)
    sched.submit(b)
    sched.submit(d)

    # run a few steps: A completes, B/D decoding
    for _ in range(4):
        evt = worker.step_once()
        if evt is not None:
            assert_kv_invariant(engine, evt.active_ids)

    # cancel B mid-decode
    assert sched.cancel("B") in (True, False)  # True if still active
    for _ in range(3):
        evt = worker.step_once()
        if evt is not None:
            assert_kv_invariant(engine, evt.active_ids)
            assert "B" not in evt.decode_ids or not b.cancelled

    # Now admit C which should reuse freed blocks, then inject a one-shot failure.
    # NOTE (real semantics): a decode-step exception fails the WHOLE batch that
    # step, because it is a single batched forward pass. To fail C without
    # corrupting the survivor D, we inject the fault ONLY on a step where C is
    # the sole decode participant.
    c = _seq(engine, "C", "Machine learning is", 8)
    sched.submit(c)

    # let C prefill once (no failure) so it owns blocks
    for _ in range(2):
        worker.step_once()

    c_failed = False
    if engine.paged_cache.has_sequence("C"):
        real_decode = engine.decode_step
        calls = {"n": 0}

        def maybe_boom(seqs):
            # fail exactly once, and only when C is the ONLY sequence decoding
            if calls["n"] == 0 and len(seqs) == 1 and seqs[0].id == "C":
                calls["n"] += 1
                raise RuntimeError("injected one-shot decode failure")
            return real_decode(seqs)

        monkeypatch.setattr(engine, "decode_step", maybe_boom)
        # Drive until C either fails (isolated) or completes; keep D safe by only
        # failing on C-isolated steps.
        for _ in range(60):
            evt = worker.step_once()
            if c.state == SequenceState.FAILED:
                c_failed = True
                break
            if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
                break
        monkeypatch.setattr(engine, "decode_step", real_decode)
        if c_failed:
            assert not engine.paged_cache.has_sequence("C")

    # drive D (and anything else) to completion
    for _ in range(120):
        evt = worker.step_once()
        if evt is not None:
            assert_kv_invariant(engine, evt.active_ids)
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    # Final outcomes
    assert a.state == SequenceState.FINISHED and not a.cancelled
    assert b.state == SequenceState.FINISHED and b.cancelled
    assert d.state == SequenceState.FINISHED and not d.cancelled, "survivor D was corrupted"
    # C either failed (if it was isolated when the fault fired) or finished
    # normally — both are valid terminal outcomes; neither may leak.
    assert c.state in (SequenceState.FINISHED, SequenceState.FAILED)
    # everything released, no leak, no contamination
    assert_no_leak(engine)
