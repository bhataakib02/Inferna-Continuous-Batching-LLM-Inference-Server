# Phase 3 — Runtime Measurement Contract

**Status:** measurement/observability contract (Phase 3 Step 5). This document
defines the *exact* semantics of every runtime measurement so that future GPU
benchmarking (a later, separately-approved phase) produces trustworthy numbers.

**Scope reminder (unchanged):** the runtime uses a physical paged KV cache with
a contiguous-gather bridge into stock Hugging Face attention. It is **NOT**
in-kernel PagedAttention. No performance numbers are asserted here.

All metrics live in the **single** Prometheus registry in
`src/metrics/exporter.py` (`REGISTRY`). There is no second metrics system, no
second event system, and no second source of truth. Physical KV facts come from
`PagedKVCache`; sequence facts from `Sequence`; batch facts from the worker's
`StepEvent`.

---

## 1. Timeline of a request and the events it produces

```
 arrival_time                first_token_time                         completion
     │                              │                                     │
     ▼                              ▼                                     ▼
  [submit] ── admit ── prefill(step k) ── decode(step k+1) ─ ... ─ decode(step k+n)
     │          │           │                  │                          │
 record_      Scheduler   prefill_step_ms   decode_step_ms            record_
 request_     admits +    histogram          histogram                completion
 start        allocates   (model time)       (model time)             (or cancel/fail)
```

Authoritative timestamps live on the `Sequence`:
* `arrival_time`  — set by the API layer when the request is accepted (wall clock).
* `first_token_time` — set by the worker when the first generated token is produced.

---

## 2. Precise semantics of each measured quantity

| Quantity | Definition | Source of truth | Where set | Clock |
|---|---|---|---|---|
| **request start** | request accepted and a `Sequence` created; `arrival_time` set | `Sequence.arrival_time` | API `app.generate` | wall |
| **request admission** | sequence leaves the pending queue, enters the active batch, moves `PENDING→PREFILLING`, accounting pages allocated | `Scheduler.step` | scheduler | n/a |
| **prefill start/end** | wall interval around the *single* batched `prefill_logits` model call | `time.perf_counter()` in worker | `WorkerLoop._step` | **model exec** |
| **first token** | first generated token sampled from the completed-prompt logits (prefill pass); `first_token_time` set | `Sequence.first_token_time` | `WorkerLoop._consume_generated_token` | wall |
| **decode step start/end** | wall interval around the *single* batched `decode_step` model call | `time.perf_counter()` in worker | `WorkerLoop._step` | **model exec** |
| **token generated** | one token appended to a `Sequence` (never on EOS) | `Sequence.generated_tokens` + `_tokens_this_step` | `_consume_generated_token` | n/a |
| **request completion** | sequence reaches terminal `FINISHED` by EOS or `max_tokens` and is *not* cancelled | `Sequence.state`, `Sequence.cancelled` | worker terminal routing | wall (latency) |
| **request failure** | sequence marked `FAILED` by a prefill/decode exception | `Sequence.state == FAILED` | worker except blocks | n/a |
| **request cancellation** | sequence cancelled via `Scheduler.cancel` (client disconnect or explicit); terminal `FINISHED` with `cancelled=True` | `Sequence.cancelled` | `Scheduler.cancel` | n/a |
| **blocks allocated** | net physical KV blocks allocated during a worker step (≥0) | `PagedKVCache.num_free_blocks()` delta | `WorkerLoop._step` | n/a |
| **blocks freed** | net physical KV blocks released during a worker step (≥0) | `PagedKVCache.num_free_blocks()` delta | `WorkerLoop._step` | n/a |
| **active batch size** | number of sequences in the active batch this step | `StepEvent.active_ids` / `Scheduler.active_batch_size()` | worker + `/metrics` | n/a |
| **queue depth** | pending queue length | `Scheduler.pending_queue_depth()` | `/metrics` | n/a |
| **KV utilization** | allocated / total physical blocks | `PagedKVCache.utilization()` | worker + `/metrics` | n/a |
| **allocation failure** | a `PagedKVCacheError` raised during prefill/decode | worker except | `WorkerLoop._step` | n/a |

### Derived definitions (canonical)
```
TTFT (per request)          = first_token_time - arrival_time          [wall clock, ms]
Request latency (per req)   = completion_time  - arrival_time          [wall clock, ms]
TPOT (per request)          = (completion_time - first_token_time)
                              / (num_generated_tokens - 1)             [wall clock, ms]
Prefill step latency        = perf_counter around prefill_logits()     [MODEL exec, ms]
Decode step latency         = perf_counter around decode_step()        [MODEL exec, ms]
```

**Wall-clock vs model-execution time — explicit separation.**
* `inferna_ttft_ms`, `inferna_tpot_ms`, `inferna_total_latency_ms` are **wall
  clock** end-to-end (they include scheduler/queue overhead and are the right
  numbers for user-facing latency).
* `inferna_prefill_step_ms`, `inferna_decode_step_ms` are **model-execution
  time only** — the `perf_counter` interval wraps just the `self.model(...)`
  call inside `prefill_logits`/`decode_step`; scheduler admission, KV
  gather/write, and sampling are outside the timed region for the step
  histograms. Scheduler overhead is therefore **never** folded into the named
  model-time metrics.

---

## 3. The metrics (single registry) and their guarantees

| Metric | Type | Labels | Owner (single writer) | Double-count-safe? |
|---|---|---|---|---|
| `inferna_active_batch_size` | Gauge | — | worker `_step` + `/metrics` (set) | yes (set) |
| `inferna_queue_depth` | Gauge | — | `/metrics` (set) | yes |
| `inferna_kv_cache_utilization` | Gauge | — | worker `_step` + `/metrics` (set) | yes |
| `inferna_kv_pages_allocated` / `_free` | Gauge | — | `/metrics` (set from `PagedKVCache`) | yes |
| `inferna_gpu_memory_used_mb` | Gauge | — | `/metrics`, **CUDA-only** | yes |
| `inferna_ttft_ms` | Histogram | quantization | `record_completion` (SOLE observer) | **yes — fixed Step 5** |
| `inferna_tpot_ms` | Histogram | quantization | `record_completion` | yes |
| `inferna_total_latency_ms` | Histogram | quantization | `record_completion` | yes |
| `inferna_prefill_step_ms` | Histogram | — | worker `_step` | yes |
| `inferna_decode_step_ms` | Histogram | — | worker `_step` | yes |
| `inferna_requests_total{status}` | Counter | status∈{received,completed,failed,cancelled,rejected} | API (received/rejected), worker (completed/failed/cancelled) | yes — mutually exclusive terminal routing |
| `inferna_tokens_generated_total` | Counter | — | worker `_step` via `record_tokens_generated` (**SOLE writer**) | **yes — fixed Step 5** |
| `inferna_kv_blocks_allocated_total` / `_freed_total` | Counter | — | worker `_step` (net deltas) | yes |
| `inferna_allocation_failures_total` | Counter | — | worker except | yes |

### Semantics corrections made in Step 5 (previously ambiguous/incorrect)
1. **`tokens_generated_total` was double-counted** — it was incremented both
   per worker step and again in `record_completion`. Fixed: the worker's precise
   per-step `record_tokens_generated` is now the **sole** writer;
   `record_completion` no longer touches it.
2. **TTFT could be double-observed** — `record_completion` re-observed TTFT and
   a separate `record_first_token` also existed. Fixed: `record_completion` is
   the **single** observer of the ttft/tpot/latency histograms;
   `record_first_token` is intentionally not also wired for the histogram.
3. **cancelled counted as completed** — a cancelled sequence is `FINISHED`, so
   `record_completion` would have counted it as `completed`. Fixed:
   `record_completion` returns early for `cancelled` sequences; the worker
   routes cancelled → `record_cancelled`.
4. **failed requests were uncounted** — the worker only routed non-cancelled
   `FINISHED` to `record_completion`, so `FAILED` never reached the `failed`
   counter. Fixed: the worker now routes `FAILED` terminal sequences to
   `record_completion` (which increments `requests_total{failed}`).

---

## 4. Invariants that must always hold (tested in Step 5)

* `free_blocks + allocated_blocks == total_capacity` at every lifecycle boundary.
* After all requests terminate: `allocated_blocks == 0`, `utilization == 0.0`,
  `pending_queue_depth == 0`, `active_batch_size == 0`.
* `active_batch_size >= 0` and `queue_depth >= 0` always.
* Sum of per-step `_tokens_this_step` over a workload == total generated tokens
  across all sequences == `inferna_tokens_generated_total` delta for the run.
* Terminal counters are mutually exclusive: a request is counted in exactly one
  of {completed, failed, cancelled} (plus one `received` at intake).
* A terminal sequence never appears in a later `StepEvent.decode_ids`.

---

## 5. Known measurement gaps / limitations (honest)

* **TTFT includes scheduler/queue wait** by definition (it is wall-clock from
  arrival). This is correct for user latency but is **not** a pure
  model-first-token time. A pure "prefill compute to first token" time is
  available only indirectly via `inferna_prefill_step_ms`.
* **Per-token wall time is amortised** — TPOT is `(end - first_token)/(n-1)`, an
  average, not a per-token distribution. Per-decode-step model time is captured
  separately by `inferna_decode_step_ms` but is per *batched step*, not per
  *sequence-token*.
* **`decode_step_ms` is per batched step, not per sequence.** With N sequences
  in a step, the histogram observes one value covering all N; per-sequence
  decode cost is not separately measurable without changing the batched
  execution (out of scope; would defeat batching).
* **GPU memory is only measurable under CUDA.** On CPU it is intentionally not
  emitted (no fabricated value).
* **Cancellation latency** is not a metric; cancellation takes effect at the
  next scheduler step (accepted Step 4 limitation).
* **Wall-clock repeatability is not guaranteed** — only *semantic* repeatability
  (identical greedy tokens, identical event membership, identical KV lifecycle)
  is guaranteed and tested. Timing histograms will vary run to run.
* **These are CPU correctness measurements.** No throughput/latency numbers in
  this document or the test suite are performance claims; real numbers require
  the later GPU phase.
