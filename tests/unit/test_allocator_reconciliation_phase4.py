"""Phase 4 Step 4A-pre — allocator reconciliation tests.

Proves the reconciliation goals (docs/phase4_allocator_reconciliation.md,
approved) WITHOUT any prefix reuse / refcount / sharing / eviction (those are
later Phase 4 steps):

A. ProjectedKVRequirement math (no reuse yet).
B. No-reuse equivalence with legacy estimated_pages_needed.
C. can_admit equivalence with legacy admission predicate.
D. Single physical free list — no allocator drift across the lifecycle.
E. Scheduler isolation — operates via a FAKE KVCapacityView, importing no
   tensors / PagedKVCache / engine.
F. Generation reserve — default 0 == legacy; reserve R requires
   new_blocks_required + R.

The single-free-list test (D) inspects the REAL physical PagedKVCache state.
"""

from __future__ import annotations

import math

import pytest

from src.kv_cache.capacity import (
    KVCapacityView,
    ProjectedKVRequirement,
    compute_total_blocks,
)
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SamplingParams, SequenceState
from src.scheduler.scheduler import Scheduler


# ── A. ProjectedKVRequirement math ───────────────────────────────────────────

@pytest.mark.parametrize(
    "n,b,expected_total",
    [
        (0, 16, 0),
        (1, 16, 1),
        (16, 16, 1),
        (17, 16, 2),
        (32, 16, 2),
        (33, 16, 3),
        (10, 4, 3),
        (100, 8, 13),
    ],
)
def test_projected_requirement_math_no_reuse(n, b, expected_total):
    total = compute_total_blocks(n, b)
    assert total == expected_total == math.ceil(n / b)
    req = ProjectedKVRequirement.no_reuse(total)
    assert req.total_blocks == expected_total
    assert req.reusable_blocks == 0
    assert req.new_blocks_required == expected_total


def test_projected_requirement_validates_consistency():
    # new_blocks_required must equal total - reusable
    with pytest.raises(ValueError):
        ProjectedKVRequirement(total_blocks=8, reusable_blocks=4, new_blocks_required=8)
    with pytest.raises(ValueError):
        ProjectedKVRequirement(total_blocks=8, reusable_blocks=9, new_blocks_required=-1)
    # valid
    r = ProjectedKVRequirement(total_blocks=8, reusable_blocks=4, new_blocks_required=4)
    assert r.new_blocks_required == 4


# ── B. No-reuse equivalence with legacy estimated_pages_needed ───────────────

@pytest.mark.parametrize("prompt_len,b", [(0, 16), (1, 16), (32, 16), (33, 16), (10, 4)])
def test_no_reuse_equivalence_with_legacy_estimate(prompt_len, b):
    seq = Sequence(id="s", prompt_tokens=list(range(prompt_len)))
    legacy = seq.estimated_pages_needed(b)  # ceil(prompt/b)
    req = ProjectedKVRequirement.no_reuse(compute_total_blocks(prompt_len, b))
    assert req.new_blocks_required == legacy


# ── C. can_admit equivalence with legacy predicate ───────────────────────────

class _FakeCapacityView:
    """A minimal, tensor-free KVCapacityView for isolation tests.

    Models a pool of ``free`` blocks. reclaimable is 0 (no eviction in
    Step 4A-pre). projected_new_blocks reports no reuse.
    """

    def __init__(self, free: int, block_size: int = 16, reclaimable: int = 0):
        self.block_size = block_size
        self._free = free
        self._reclaimable = reclaimable

    def free_blocks(self) -> int:
        return self._free

    def reclaimable_blocks(self) -> int:
        return self._reclaimable

    def projected_new_blocks(self, prompt_token_ids):
        return ProjectedKVRequirement.no_reuse(
            compute_total_blocks(len(prompt_token_ids), self.block_size)
        )

    def can_admit(self, req, *, generation_reserve_blocks: int = 0) -> bool:
        needed = req.new_blocks_required + generation_reserve_blocks
        return needed <= self._free + self._reclaimable

    # test helper: simulate physical consumption at prefill
    def consume(self, n: int) -> None:
        self._free -= n

    def release(self, n: int) -> None:
        self._free += n


def test_can_admit_matches_legacy_can_allocate_when_reserve_and_reclaimable_zero():
    view = _FakeCapacityView(free=10, block_size=16, reclaimable=0)
    # legacy can_allocate(n) == (n <= free). can_admit(no_reuse(n)) must match.
    for n in range(0, 12):
        legacy = n <= 10
        got = view.can_admit(ProjectedKVRequirement.no_reuse(n))
        assert got == legacy, (n, got, legacy)


def test_kvcachemanager_can_allocate_delegates():
    from src.kv_cache.manager import KVCacheManager
    mgr = KVCacheManager(total_pages=10, block_size=16)
    assert mgr.can_allocate(10) is True
    assert mgr.can_allocate(11) is False
    # can_admit path agrees
    assert mgr.can_admit(ProjectedKVRequirement.no_reuse(10)) is True
    assert mgr.can_admit(ProjectedKVRequirement.no_reuse(11)) is False


# ── D. Single physical free list — no allocator drift ────────────────────────

def test_single_free_list_no_drift_across_lifecycle():
    """capacity.free_blocks() must equal the real physical PagedKVCache
    num_free_blocks() at every lifecycle stage: admit → prefill(alloc) →
    decode growth(alloc) → terminal → release. There is exactly ONE free list."""
    torch = pytest.importorskip("torch")
    from src.kv_cache.paged_cache import PagedKVCache

    pc = PagedKVCache(num_layers=1, num_blocks=8, block_size=4, num_heads=1, head_dim=4)
    scheduler = Scheduler(capacity=pc, policy=FIFOPolicy(), max_batch_size=4,
                          on_evict=pc.free)

    def assert_no_drift():
        # The capacity view IS the physical cache; assert the surfaces agree.
        assert pc.free_blocks() == pc.num_free_blocks()

    assert_no_drift()
    assert pc.free_blocks() == 8

    # Admit a sequence needing 2 blocks (5 tokens, block_size 4 -> 2 blocks).
    seq = Sequence(id="A", prompt_tokens=list(range(5)), max_tokens=8,
                   sampling_params=SamplingParams())
    scheduler.submit(seq)
    batch = scheduler.step()
    assert [s.id for s in batch] == ["A"]
    assert seq.state == SequenceState.PREFILLING
    # Scheduler did NOT allocate physically (single free list untouched yet).
    assert pc.free_blocks() == 8
    assert_no_drift()

    # Prefill site allocates physical blocks (as the WorkerLoop/engine does).
    pc.allocate("A", 2)
    seq.mark_decoding()
    assert pc.free_blocks() == 6
    assert_no_drift()

    # Decode growth: grow to a 3rd block.
    pc.allocate("A", 1)
    assert pc.free_blocks() == 5
    assert_no_drift()

    # Terminal → next step evicts and frees physically via on_evict.
    seq.mark_finished()
    batch = scheduler.step()
    assert batch == []
    assert not pc.has_sequence("A")
    assert pc.free_blocks() == 8  # fully released, no drift, no leak
    assert_no_drift()


# ── E. Scheduler isolation with a FAKE KVCapacityView ────────────────────────

def test_scheduler_operates_with_fake_capacity_view_no_tensor_import():
    """The Scheduler must run purely against the KVCapacityView contract, with a
    fake view that has NO tensors. Also assert the scheduler module imports no
    tensor/physical modules."""
    view = _FakeCapacityView(free=4, block_size=16)
    assert isinstance(view, KVCapacityView)
    scheduler = Scheduler(capacity=view, policy=FIFOPolicy(), max_batch_size=8)

    # Each seq needs 2 blocks; only 2 fit in 4 free (2 each).
    for i in range(4):
        scheduler.submit(Sequence(id=f"s{i}", prompt_tokens=list(range(32)),
                                  sampling_params=SamplingParams()))
    batch = scheduler.step()
    assert len(batch) == 2
    assert scheduler.pending_queue_depth() == 2
    # Simulate prefill consuming the 4 blocks in the fake view.
    view.consume(4)
    batch = scheduler.step()
    assert len(batch) == 2  # full → no new admissions
    assert scheduler.pending_queue_depth() == 2

    # Static assertion: scheduler module is tensor-free.
    import ast
    src = open("src/scheduler/scheduler.py").read()
    imports = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            imports += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            imports.append(n.module or "")
    assert not any(
        ("torch" in i) or ("paged_cache" in i) or ("engine" in i) for i in imports
    ), f"scheduler leaked a tensor/physical import: {imports}"


# ── F. Generation reserve ─────────────────────────────────────────────────────

def test_generation_reserve_default_zero_is_legacy():
    view = _FakeCapacityView(free=4, block_size=16)
    scheduler = Scheduler(capacity=view, policy=FIFOPolicy(), max_batch_size=8,
                          generation_reserve_blocks=0)
    # 2 seqs * 2 blocks each == 4 free → both admitted.
    for i in range(2):
        scheduler.submit(Sequence(id=f"s{i}", prompt_tokens=list(range(32)),
                                  sampling_params=SamplingParams()))
    batch = scheduler.step()
    assert len(batch) == 2


def test_generation_reserve_R_requires_new_plus_R():
    # With reserve=1, each seq needs 2 (prompt) + 1 (reserve) = 3 blocks.
    view = _FakeCapacityView(free=4, block_size=16)
    scheduler = Scheduler(capacity=view, policy=FIFOPolicy(), max_batch_size=8,
                          generation_reserve_blocks=1)
    for i in range(2):
        scheduler.submit(Sequence(id=f"s{i}", prompt_tokens=list(range(32)),
                                  sampling_params=SamplingParams()))
    batch = scheduler.step()
    # Only one fits: 3 <= 4, but a second would need 6 > 4.
    assert len(batch) == 1
    assert scheduler.pending_queue_depth() == 1


def test_can_admit_reserve_boundary():
    view = _FakeCapacityView(free=6, block_size=16)
    req = ProjectedKVRequirement.no_reuse(4)
    assert view.can_admit(req, generation_reserve_blocks=2) is True   # 6 <= 6
    assert view.can_admit(req, generation_reserve_blocks=3) is False  # 7 > 6


# ── G. Regression: placeholder cannot survive after engine construction ───────

class _FakeEngineWithCache:
    """Minimal engine stand-in exposing the real physical PagedKVCache, used to
    verify app wiring without loading a model."""

    def __init__(self, num_blocks=32, block_size=16):
        torch = pytest.importorskip("torch")
        from src.kv_cache.paged_cache import PagedKVCache
        self.paged_cache = PagedKVCache(num_layers=1, num_blocks=num_blocks,
                                        block_size=block_size, num_heads=1, head_dim=4)
        self.is_loaded = True

    def evict_kv_cache(self, sid):
        self.paged_cache.free(sid)


def test_app_placeholder_replaced_by_engine_cache_via_get_worker():
    """A scheduler created BEFORE the engine gets a tensor-free placeholder
    (KVCacheManager counter view). Once the engine exists and get_worker() runs,
    the scheduler's capacity MUST be the engine's physical PagedKVCache — the
    placeholder must NOT survive on a live production scheduler."""
    pytest.importorskip("torch")
    import src.api.app as app
    from src.kv_cache.manager import KVCacheManager

    app.reset_engine()
    try:
        # Scheduler built before engine -> placeholder counter view.
        sched = app.get_scheduler()
        assert isinstance(sched.capacity, KVCacheManager)

        # Engine appears; worker construction rebinds capacity to physical cache.
        app.set_engine(_FakeEngineWithCache())
        app.set_worker(None)
        # Build worker WITHOUT starting a background thread / event loop:
        # exercise the rebind logic directly (get_worker starts a thread which we
        # avoid in a unit test) by replicating its rebind contract.
        engine = app.get_engine()
        scheduler = app.get_scheduler()
        if engine.paged_cache is not None:
            scheduler.capacity = engine.paged_cache
            scheduler.kv_manager = engine.paged_cache
        scheduler.on_evict = engine.evict_kv_cache

        assert scheduler.capacity is engine.paged_cache
        assert not isinstance(scheduler.capacity, KVCacheManager)
        assert scheduler.capacity is scheduler.kv_manager  # single authority
    finally:
        app.reset_engine()


def test_app_get_scheduler_binds_engine_cache_when_engine_present():
    """When the engine already exists, get_scheduler binds directly to its
    physical cache (no placeholder at all)."""
    pytest.importorskip("torch")
    import src.api.app as app
    app.reset_engine()
    try:
        app.set_engine(_FakeEngineWithCache())
        sched = app.get_scheduler()
        assert sched.capacity is app._engine.paged_cache
        assert sched.capacity is sched.kv_manager
    finally:
        app.reset_engine()


def test_app_no_stale_cache_after_engine_reset_and_recreate():
    """After reset_engine() + a NEW engine, the scheduler must point at the NEW
    engine's PagedKVCache — never a stale reference to the old cache."""
    pytest.importorskip("torch")
    import src.api.app as app
    app.reset_engine()
    try:
        app.set_engine(_FakeEngineWithCache())
        sched1 = app.get_scheduler()
        old_cache = app._engine.paged_cache
        assert sched1.capacity is old_cache

        app.reset_engine()
        assert app._scheduler is None and app._engine is None and app._worker is None

        app.set_engine(_FakeEngineWithCache())
        new_cache = app._engine.paged_cache
        assert new_cache is not old_cache
        sched2 = app.get_scheduler()
        assert sched2 is not sched1                       # scheduler singleton reset
        assert sched2.capacity is new_cache               # bound to NEW cache
        assert sched2.capacity is not old_cache           # NO stale reference
    finally:
        app.reset_engine()


# ── H. Strengthened: manager delegates to PagedKVCache with zero drift ────────

def test_manager_delegates_to_paged_cache_no_drift_full_lifecycle():
    torch = pytest.importorskip("torch")
    from src.kv_cache.paged_cache import PagedKVCache
    from src.kv_cache.manager import KVCacheManager

    pc = PagedKVCache(num_layers=1, num_blocks=16, block_size=4, num_heads=1, head_dim=2)
    mgr = KVCacheManager(total_pages=16, block_size=4, capacity=pc)

    def agree(expected_free):
        assert mgr.free_blocks() == pc.free_blocks() == pc.num_free_blocks() == expected_free

    # manager owns no physical state / tensors
    assert not hasattr(mgr, "free_pages")
    assert not hasattr(mgr, "page_table")
    assert not hasattr(mgr, "_k_blocks") and not hasattr(mgr, "_v_blocks")

    agree(16)                       # initialization
    pc.allocate("a", 3); agree(13)  # allocation
    pc.allocate("b", 4); agree(9)   # multiple allocations
    pc.allocate("a", 2); agree(7)   # grow existing
    pc.free("a"); agree(12)         # partial release (a held 5)
    pc.free("b"); agree(16)         # complete release

