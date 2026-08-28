"""Continuous batching runtime test (CPU, real tiny model).

Drives the real Scheduler + WorkerLoop step loop deterministically (no
background thread) and injects new requests *while others are decoding*. The
assertions run against the worker's real StepEvent instrumentation log — the
event log is produced by actual execution, not hard-coded.

Marked ``model``; deselect with: pytest -m "not model".
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("USE_TF", "0")

pytest.importorskip("torch")
pytest.importorskip("transformers")

# These tests load a real (tiny) HF model and drive the real worker loop. Mark
# the whole module so the suite is honestly partitionable:
#   `pytest -m "not model"` skips them.
pytestmark = pytest.mark.model

from src.engine.engine import InferenceEngine  # noqa: E402
from src.kv_cache.manager import KVCacheManager  # noqa: E402
from src.scheduler.policy import FIFOPolicy  # noqa: E402
from src.scheduler.request import Sequence, SamplingParams  # noqa: E402
from src.scheduler.scheduler import Scheduler  # noqa: E402
from src.engine.worker import WorkerLoop  # noqa: E402

MODEL = os.environ.get("TEST_MODEL", "gpt2")
GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


@pytest.fixture(scope="module")
def engine():
    try:
        eng = InferenceEngine(MODEL, "fp16")
        eng._kv_num_blocks = 256
        eng._kv_block_size = 16
        eng.load()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Could not load model {MODEL!r}: {e}")
    return eng


def _make_worker(engine):
    kv = KVCacheManager(total_pages=256, block_size=16)
    sched = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8,
                      on_evict=engine.evict_kv_cache)
    worker = WorkerLoop(scheduler=sched, engine=engine)
    return worker, sched


def _seq(engine, sid, prompt, max_tokens):
    return Sequence(id=sid, prompt_tokens=engine.tokenize(prompt),
                    max_tokens=max_tokens, sampling_params=GREEDY, arrival_time=0.0)


def test_new_requests_join_active_decode(engine):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)

    # A and B start.
    sched.submit(_seq(engine, "A", "The capital of France is", max_tokens=12))
    sched.submit(_seq(engine, "B", "Once upon a time", max_tokens=12))

    # Step until A and B are both actively decoding.
    for _ in range(3):
        worker.step_once()

    # C arrives while A/B decode.
    sched.submit(_seq(engine, "C", "Machine learning is", max_tokens=12))
    worker.step_once()
    worker.step_once()

    # D arrives later.
    sched.submit(_seq(engine, "D", "In the beginning", max_tokens=12))
    for _ in range(20):
        if worker.step_once() is None:
            break

    log = list(worker.step_log)
    assert log, "no runtime steps were recorded"

    # Build a human-readable membership timeline from REAL instrumentation.
    timeline = [(e.step, sorted(e.active_ids)) for e in log]

    # C must appear in the active set only after it was submitted (i.e. it
    # joined an already-running batch — the definition of continuous batching).
    steps_with_c = [s for s, ids in timeline if "C" in ids]
    steps_with_ab_only = [s for s, ids in timeline if set(ids) == {"A", "B"}]
    assert steps_with_ab_only, "expected at least one step with only A,B active"
    assert steps_with_c, "C never joined the active batch"
    assert min(steps_with_c) > min(steps_with_ab_only), \
        "C should join AFTER A,B were already decoding"

    # D joined after C.
    steps_with_d = [s for s, ids in timeline if "D" in ids]
    assert steps_with_d, "D never joined the active batch"
    assert min(steps_with_d) > min(steps_with_c)

    # All four eventually complete and their physical KV blocks are released.
    for _ in range(60):
        if worker.step_once() is None and sched.active_batch_size() == 0:
            break
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks, \
        "KV blocks leaked after all sequences finished"


def test_completed_requests_release_kv_and_free_pages(engine):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    free_before = engine.paged_cache.num_free_blocks()

    sched.submit(_seq(engine, "X", "The capital of France is", max_tokens=6))
    # Run to completion.
    for _ in range(40):
        worker.step_once()
        if sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    assert engine.paged_cache.num_free_blocks() == free_before, \
        "physical KV blocks not fully released after completion"
    assert sched.kv_manager.num_free_pages() == sched.kv_manager.total_pages, \
        "scheduler metadata pages not released after completion"


def test_step_log_membership_matches_forward_participation(engine):
    """Every id listed as decode_ids in a step must have had KV context in the
    engine at that step (i.e. instrumentation reflects real participation)."""
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    sched.submit(_seq(engine, "P", "Hello world", max_tokens=5))
    sched.submit(_seq(engine, "Q", "Good morning", max_tokens=5))

    for _ in range(30):
        evt = worker.step_once()
        if evt is None:
            break
        for sid in evt.decode_ids:
            # A decoding sequence must own >=1 physical block with context.
            assert engine.paged_cache.sequence_length(sid) >= 1
