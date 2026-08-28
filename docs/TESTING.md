# Testing Strategy — Inferna

Testing exists to make NFR-9 (unit coverage of core logic) and the correctness invariants in `design.md §1.5` verifiable, not just asserted.

## 1. Test Pyramid
```
        ┌───────────────┐
        │  E2E / load     │  benchmarks/load_test.py runs, small scale, in CI
        ├───────────────┤
        │  Integration     │  API → Scheduler → Engine → KV-Cache, mocked model
        ├───────────────┤
        │  Unit               │  Scheduler, KVCacheManager, SchedulingPolicy, sampling
        └───────────────┘
```

## 2. Unit Tests (`tests/unit/`)

### `test_kv_cache_manager.py`
- Allocating pages reduces the free list by exactly the requested count.
- Freeing a sequence's pages returns all of them to the free list, and exactly once (double-free is a no-op, not a crash — per `design.md §1.5`).
- `can_allocate` returns `False` when requested pages exceed the free list size; `True` otherwise.
- Invariant test: after any sequence of random alloc/free operations, `len(free_pages) + sum(len(v) for v in page_table.values()) == total_pages` always holds (property-based test, e.g. via `hypothesis`).

### `test_scheduler.py`
- A sequence in `PENDING` is admitted only when `can_allocate` returns `True` for its estimated page requirement.
- A `FINISHED` sequence is evicted at the start of the next `step()` and its pages are freed before new admissions are attempted that same step.
- Backpressure: when capacity is exhausted, `step()` does not admit further sequences but does not raise — remaining pending sequences stay in the queue for the next step.
- A single sequence marked `FAILED` mid-batch does not affect the state of other sequences in the same batch.

### `test_policy.py`
- `FIFOPolicy.select_admissions` admits in arrival order and never exceeds `capacity_pages`.
- `SchedulingPolicy` implementations are pure: calling with the same inputs twice produces the same output, and the input `pending` list is not mutated.

### `test_sampling.py`
- `sample_token` with `temperature=0.0` is deterministic (greedy) across repeated calls with the same logits.
- Top-p filtering excludes tokens outside the nucleus given a synthetic logits distribution with a known analytical answer.

## 3. Integration Tests (`tests/integration/`)
- Full request lifecycle against a **mocked** InferenceEngine (returns canned tokens) to verify: API → Scheduler → eviction → metrics recording, end-to-end, without requiring a GPU or real model weights (keeps CI fast and hardware-independent).
- Streaming: verify SSE events arrive in order and terminate with `[DONE]`.
- Auth: requests without a valid API key are rejected before reaching the Scheduler.
- OOM path: KV-Cache Manager configured with an artificially small `total_pages` to force the backpressure path deterministically, and verify the request is queued (not dropped) and later succeeds once capacity frees up.

## 4. Model-in-the-loop Tests (`tests/model/`, run manually or on a GPU-enabled CI runner, not on every commit)
- Load the real (small) model and run a handful of generations, asserting outputs are non-empty and coherent-length (not a quality judgment — that's the eval harness's job, see `docs/BENCHMARKING.md`).
- Perplexity sanity check after any scheduler/engine change: perplexity on the fixed eval set (see SRS §6.2) must not regress beyond a documented tolerance vs. the last known-good baseline — this is the guardrail against the "continuous batching silently corrupts generation" risk flagged in `SRS §10`.

## 5. Load / Benchmark Tests (`benchmarks/`, not part of the standard test suite)
Run manually per `docs/BENCHMARKING.md`. Not gated in CI due to GPU cost/time, but a small-scale smoke version (few requests, tiny model) can run in CI to catch load-test-harness regressions.

## 6. CI Pipeline
```
lint (ruff) → type-check (mypy) → unit tests → integration tests (mocked engine) → build docker image
```
GPU-dependent tests (model-in-the-loop, full benchmarks) run separately, triggered manually or on a schedule, not on every push — documented explicitly so it's clear this is a deliberate cost/speed tradeoff, not a coverage gap being hidden.

## 7. Coverage Target
Core modules (`scheduler/`, `kv_cache/`) target ≥85% line coverage on unit tests specifically — chosen because these are the modules whose correctness this entire project's technical claim rests on. `engine/` and `api/` target ≥60%, since much of their logic is thin orchestration around well-tested libraries (PyTorch, FastAPI) rather than original algorithmic logic.
