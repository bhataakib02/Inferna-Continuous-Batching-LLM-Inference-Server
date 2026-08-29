"""Phase 3 Step 4 — no-model unit tests: cancellation semantics, KV-release
accounting, double-free protection, and metric recorders.

These use the real Scheduler + KVCacheManager + PagedKVCache accounting without
loading a model (a lightweight fake engine drives only the parts the scheduler
touches: on_evict). The live-worker + real-model proofs live in the
model-marked ``test_lifecycle_hardening_phase4.py``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.kv_cache.manager import KVCacheManager
from src.kv_cache.paged_cache import PagedKVCache, PagedKVCacheError
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SamplingParams, SequenceState
from src.scheduler.scheduler import Scheduler


def _seq(sid, plen=4, max_tokens=5):
    return Sequence(id=sid, prompt_tokens=list(range(plen)), max_tokens=max_tokens,
                    sampling_params=SamplingParams(0.0, 1.0))


def _sched_with_physical(num_blocks=16, block_size=4):
    """Scheduler whose on_evict releases blocks in a real PagedKVCache, mirroring
    production wiring (app.get_worker sets scheduler.on_evict = engine.evict_kv_cache)."""
    pc = PagedKVCache(num_layers=1, num_blocks=num_blocks, block_size=block_size,
                      num_heads=1, head_dim=1, dtype=torch.float32, device="cpu")
    kv = KVCacheManager(total_pages=num_blocks, block_size=block_size)
    sched = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8,
                      on_evict=pc.free)
    return sched, kv, pc


# ── mark_cancelled reuses the terminal FINISHED state (no new state) ──────────

def test_mark_cancelled_is_terminal_finished_with_flag():
    s = _seq("A")
    assert s.state == SequenceState.PENDING
    assert s.cancelled is False
    s.mark_cancelled()
    assert s.state == SequenceState.FINISHED  # reuses existing terminal state
    assert s.cancelled is True
    assert s.is_finished() is True
    # idempotent
    s.mark_cancelled()
    assert s.state == SequenceState.FINISHED and s.cancelled is True


# ── cancellation: pending / admitted / unknown ───────────────────────────────

def test_cancel_pending_removes_and_frees():
    sched, kv, pc = _sched_with_physical()
    s = _seq("A")
    sched.submit(s)
    assert sched.pending_queue_depth() == 1
    assert sched.cancel("A") is True
    assert sched.pending_queue_depth() == 0
    assert s.state == SequenceState.FINISHED and s.cancelled
    # nothing was allocated; accounting + physical remain full
    assert kv.num_free_pages() == kv.total_pages
    assert pc.num_free_blocks() == pc.num_blocks


def test_cancel_admitted_active_releases_on_next_step():
    sched, kv, pc = _sched_with_physical()
    s = _seq("A", plen=4)
    sched.submit(s)
    batch = sched.step()                      # admits A -> PREFILLING
    assert [x.id for x in batch] == ["A"]
    # Phase 4 Step 4A-pre: admission NO LONGER shadow-allocates accounting pages.
    # Physical allocation happens at the prefill site (worker), so we simulate it
    # here. The physical PagedKVCache is the single source of truth.
    pc.allocate("A", 0)
    pc.append("A", [(torch.randn(4, 1, 1), torch.randn(4, 1, 1))])
    assert pc.has_sequence("A")
    used_before = pc.num_blocks - pc.num_free_blocks()
    assert used_before > 0                    # physical blocks are held

    assert sched.cancel("A") is True
    assert s.state == SequenceState.FINISHED and s.cancelled
    # A is terminal; the next step's eviction pass frees physical KV via on_evict.
    sched.step()
    assert sched.active_batch_size() == 0
    assert pc.num_free_blocks() == pc.num_blocks       # physical released via on_evict
    assert not pc.has_sequence("A")


def test_cancel_unknown_returns_false():
    sched, kv, pc = _sched_with_physical()
    assert sched.cancel("ghost") is False


def test_cancelled_active_not_readmitted_or_decoded():
    sched, kv, pc = _sched_with_physical()
    a, b = _seq("A"), _seq("B")
    sched.submit(a)
    sched.submit(b)
    sched.step()  # admit both
    sched.cancel("A")
    batch = sched.step()  # A evicted, B remains
    ids = [s.id for s in batch]
    assert "A" not in ids, "cancelled sequence re-entered the active batch"
    assert "B" in ids, "sibling wrongly removed"


# ── KV release invariant + double-free protection (PagedKVCache contract) ─────

def test_kv_release_invariant_and_double_free():
    sched, kv, pc = _sched_with_physical(num_blocks=8, block_size=4)

    def invariant():
        owned = len(pc.ownership_map())
        assert pc.num_free_blocks() + owned == pc.num_blocks

    for i in range(10):
        sid = f"s{i}"
        pc.allocate(sid, 0)
        pc.append(sid, [(torch.randn(5, 1, 1), torch.randn(5, 1, 1))])
        invariant()
        pc.free(sid)
        pc.free(sid)   # double-free must be a safe no-op (existing contract)
        invariant()

    assert pc.num_free_blocks() == pc.num_blocks
    assert len(pc.ownership_map()) == 0


# ── metric recorders exist and touch only the single REGISTRY ────────────────

def test_metric_recorders_single_registry():
    from src.metrics import exporter as m

    before = m.get_metrics_text().decode()
    m.record_rejected()
    m.record_cancelled()
    m.record_allocation_failure()
    m.record_blocks_allocated(3)
    m.record_blocks_freed(2)
    m.record_prefill_step(1.5)
    m.record_decode_step(0.5)
    m.record_tokens_generated(4)
    after = m.get_metrics_text().decode()

    # All new series live in the single REGISTRY exposition.
    for name in [
        "inferna_kv_blocks_allocated_total",
        "inferna_kv_blocks_freed_total",
        "inferna_allocation_failures_total",
        "inferna_prefill_step_ms",
        "inferna_decode_step_ms",
        "inferna_requests_total",
    ]:
        assert name in after, f"{name} missing from single registry exposition"
    assert len(after) >= len(before)
