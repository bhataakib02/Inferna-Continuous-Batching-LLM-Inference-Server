"""Phase 3 Step 5 — repeatability + batch/KV measurement (model-marked).

Drives the deterministic workload fixture through the REAL Scheduler +
WorkerLoop + PagedKVCache and proves:

5.4 batch measurement: StepEvent captures step number, prefill/decode ids,
    active ids, blocks allocated/freed, all from real runtime state.
5.5 KV utilization: free + allocated == capacity at boundaries; fragmentation +
    reuse; allocation failure is explicit; final utilization returns to zero.
5.8 repeatability: identical greedy token outputs across repeated runs; identical
    event membership; no state leak; KV + queues return to empty.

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
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import SequenceState
from src.scheduler.scheduler import Scheduler
from tests.fixtures.deterministic_workload import GREEDY_SMOKE, build_sequences

MODEL = os.environ.get("TEST_MODEL", "gpt2")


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
    sched = Scheduler(kv_manager=kv, policy=FIFOPolicy(),
                      max_batch_size=GREEDY_SMOKE.max_batch_size,
                      on_evict=engine.evict_kv_cache)
    return WorkerLoop(scheduler=sched, engine=engine), sched


def _run_workload(engine):
    """Run GREEDY_SMOKE to completion through the real worker.
    Returns (outputs_by_id, step_log_snapshot)."""
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    seqs = build_sequences(GREEDY_SMOKE, engine.tokenize)
    by_id = {s.id: s for s in seqs}
    for s in seqs:
        sched.submit(s)

    for _ in range(400):
        evt = worker.step_once()
        if evt is not None:
            # capacity invariant at every real step boundary
            pc = engine.paged_cache
            owned = len(pc.ownership_map())
            assert pc.num_free_blocks() + owned == pc.num_blocks
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    outputs = {sid: list(s.generated_tokens) for sid, s in by_id.items()}
    log = [(e.step, tuple(sorted(e.active_ids)), tuple(sorted(e.decode_ids)),
            e.blocks_allocated, e.blocks_freed) for e in worker.step_log]
    # cleanup residue
    assert sched.pending_queue_depth() == 0
    assert sched.active_batch_size() == 0
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks
    return outputs, log


# ── 5.8 repeatability ─────────────────────────────────────────────────────────

def test_workload_is_semantically_repeatable(engine):
    out1, log1 = _run_workload(engine)
    out2, log2 = _run_workload(engine)
    out3, log3 = _run_workload(engine)

    # identical greedy token outputs across runs
    assert out1 == out2 == out3, "greedy token outputs differ across repeated runs"
    # identical event membership sequence (step/active/decode/alloc/free tuples)
    assert log1 == log2 == log3, "event membership/lifecycle differs across runs"
    # every sequence actually produced its full token budget
    for sid, toks in out1.items():
        assert len(toks) == GREEDY_SMOKE.max_tokens


def test_no_state_leak_between_runs(engine):
    _run_workload(engine)
    # after a run, both the physical cache and scheduler must be empty; a fresh
    # run must start from a clean pool.
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks
    assert engine.paged_cache.ownership_map() == {}
    _run_workload(engine)
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks


# ── 5.4 batch measurement ─────────────────────────────────────────────────────

def test_step_events_capture_real_batch_measurements(engine):
    _, log = _run_workload(engine)
    assert log, "no step events recorded"
    steps = [t[0] for t in log]
    # step numbers strictly increasing
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    # at least one step allocated blocks (prefill) and at least one freed (evict)
    assert any(alloc > 0 for _, _, _, alloc, _ in log), "no allocation observed"
    assert any(freed > 0 for _, _, _, _, freed in log), "no release observed"
    # decode ids are always a subset of active ids at each step
    for step, active, decode, _, _ in log:
        assert set(decode).issubset(set(active))


def test_blocks_allocated_freed_reconcile_over_workload(engine):
    _, log = _run_workload(engine)
    total_alloc = sum(alloc for _, _, _, alloc, _ in log)
    total_freed = sum(freed for _, _, _, _, freed in log)
    # Over a workload that starts and ends empty, everything allocated is freed.
    assert total_alloc == total_freed, f"alloc {total_alloc} != freed {total_freed}"
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks


# ── 5.5 KV utilization + allocation failure ───────────────────────────────────

def test_kv_utilization_bounds_and_return_to_zero(engine):
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    seqs = build_sequences(GREEDY_SMOKE, engine.tokenize)
    for s in seqs:
        sched.submit(s)
    peak = 0.0
    for _ in range(400):
        evt = worker.step_once()
        u = engine.paged_cache.utilization()
        assert 0.0 <= u <= 1.0
        peak = max(peak, u)
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break
    assert peak > 0.0, "workload never used any KV"
    assert engine.paged_cache.utilization() == 0.0, "KV utilization did not return to zero"


def test_allocation_failure_is_explicit_under_tiny_capacity(engine, monkeypatch):
    """With a deliberately tiny physical pool, admitting more than fits must
    surface an explicit allocation failure (not silent overflow), and no leak."""
    from src.metrics import exporter as m
    from src.kv_cache.paged_cache import PagedKVCache, PagedKVCacheError

    # Shrink the physical pool to force exhaustion during prefill append.
    small = PagedKVCache(
        num_layers=engine.paged_cache.num_layers,
        num_blocks=1, block_size=4,
        num_heads=engine.paged_cache.num_heads,
        head_dim=engine.paged_cache.head_dim,
        dtype=engine.paged_cache.dtype, device=engine.paged_cache.device,
    )
    monkeypatch.setattr(engine, "paged_cache", small)
    worker, sched = _make_worker(engine)

    # A long prompt needs more than 1 block of 4 -> append will exhaust.
    from src.scheduler.request import Sequence, SamplingParams
    long_prompt = engine.tokenize("The capital of France is a very old and famous city")
    s = Sequence(id="BIG", prompt_tokens=long_prompt, max_tokens=4,
                 sampling_params=SamplingParams(0.0, 1.0), arrival_time=0.0)
    sched.submit(s)

    before_fail = None
    txt = m.get_metrics_text().decode()
    for line in txt.splitlines():
        if line.startswith("inferna_allocation_failures_total"):
            before_fail = float(line.split()[-1])
    before_fail = before_fail or 0.0

    worker.step_once()  # prefill -> append exceeds 1-block capacity -> PagedKVCacheError

    assert s.state == SequenceState.FAILED, "capacity exhaustion did not fail the sequence"
    assert not small.has_sequence("BIG"), "failed sequence left KV allocated (leak)"
    assert small.num_free_blocks() == small.num_blocks, "blocks leaked after allocation failure"
    # allocation-failure metric incremented
    after_txt = m.get_metrics_text().decode()
    after_fail = 0.0
    for line in after_txt.splitlines():
        if line.startswith("inferna_allocation_failures_total"):
            after_fail = float(line.split()[-1])
    assert after_fail >= before_fail + 1
