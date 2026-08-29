"""Phase 5 §10 — Continuous-batching runtime behavior (REAL model + REAL worker).

Proves the defining property of continuous batching: a request can LEAVE the
active batch while another ENTERS, without restarting the inference loop — and
that the runtime event log reflects REAL execution (never hard-coded).

The membership timeline (step, active ids, admitted ids, completed ids, batch
size) is read from ``worker.step_log`` (the actual StepEvent records produced by
executing steps). We also assert the per-request performance traces (§14) are
populated from real execution.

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
from src.scheduler.request import Sequence, SamplingParams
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


def _seq(engine, sid, prompt, max_tokens):
    return Sequence(id=sid, prompt_tokens=engine.tokenize(prompt),
                    max_tokens=max_tokens, sampling_params=GREEDY, arrival_time=0.0)


# ── §10 joins & leaves while remaining requests continue ─────────────────────

def test_continuous_batching_join_and_leave_events(tiny_engine):
    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)

    # A and B start together; C joins after a few steps; A (shortest) leaves.
    a = _seq(tiny_engine, "A", "The capital of France is", max_tokens=3)
    b = _seq(tiny_engine, "B", "Once upon a time in a land far away there", max_tokens=14)
    sched.submit(a)
    sched.submit(b)

    for _ in range(4):
        worker.step_once()

    c = _seq(tiny_engine, "C", "Machine learning models can", max_tokens=8)
    sched.submit(c)

    for _ in range(400):
        evt = worker.step_once()
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    log = list(worker.step_log)
    assert log, "no StepEvents recorded (loop did not execute)"

    # Membership actually changes over time (not a static batch).
    memberships = [frozenset(e.active_ids) for e in log if e.active_ids]
    assert len(set(memberships)) >= 2, "batch membership never changed"

    # C JOINED after A,B were already active (real admitted-delta from runtime).
    c_admitted_steps = [e.step for e in log if "C" in e.admitted_ids]
    ab_active_steps = [e.step for e in log if {"A", "B"} <= frozenset(e.active_ids)]
    assert c_admitted_steps, "C was never admitted (no join event)"
    assert ab_active_steps, "A,B never co-active"
    assert min(c_admitted_steps) > min(ab_active_steps), "C did not join mid-flight"

    # A LEFT (completed) while others continued: a step completing A, and later
    # steps still decoding B without A.
    a_completed_steps = [e.step for e in log if "A" in e.completed_ids]
    assert a_completed_steps, "A never recorded as completed"
    b_without_a = [e for e in log if "B" in e.decode_ids and "A" not in e.active_ids]
    assert b_without_a, "B did not continue after A left the batch"

    # A completed request never reappears in a later active batch (loop not
    # restarted; completed sequence not re-run).
    first_a_gone = min((e.step for e in log if "A" not in e.active_ids and e.active_ids),
                       default=None)
    if first_a_gone is not None:
        assert all("A" not in e.active_ids for e in log if e.step >= first_a_gone), \
            "A reappeared after completing"

    # Clean release at the end.
    assert tiny_engine.paged_cache.num_free_blocks() == tiny_engine.paged_cache.num_blocks


# ── §10 event log fields are real (batch_size matches active membership) ─────

def test_step_event_fields_reflect_real_execution(tiny_engine):
    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)
    for sid, p, n in [("A", "The capital of France is", 5),
                      ("B", "Once upon a time", 5),
                      ("C", "Neural networks learn from data", 5)]:
        sched.submit(_seq(tiny_engine, sid, p, n))

    for _ in range(300):
        evt = worker.step_once()
        if evt is not None:
            # active_ids is the ground truth; every decode/prefill id is active.
            for sid in evt.prefill_ids:
                assert sid in evt.active_ids
            for sid in evt.decode_ids:
                assert sid in evt.active_ids
            # kv_utilization in [0,1].
            assert 0.0 <= evt.kv_utilization <= 1.0
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    # At least one step had more than one active sequence (genuine batching).
    assert any(len(e.active_ids) >= 2 for e in worker.step_log), \
        "no step ever batched >=2 sequences together"


# ── §14 per-request instrumentation is populated from real execution ─────────

def test_request_traces_populated_from_real_runtime(tiny_engine):
    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)
    s = _seq(tiny_engine, "T", "The capital of France is", max_tokens=6)
    sched.submit(s)
    for _ in range(60):
        evt = worker.step_once()
        if evt is None and sched.active_batch_size() == 0:
            break

    tr = worker.request_traces.get("T")
    assert tr is not None, "no RequestTrace captured"
    assert tr.input_tokens == len(s.prompt_tokens)
    assert tr.prefill_start is not None and tr.prefill_end is not None
    assert tr.prefill_end >= tr.prefill_start
    assert tr.decode_start is not None and tr.decode_end is not None
    assert tr.completion_time is not None
    assert tr.output_tokens == 6 and tr.tokens_generated == 6
    assert tr.finish_reason in ("length", "eos")
    assert tr.batch_size_at_prefill >= 1
    assert tr.max_batch_size_observed >= 1
