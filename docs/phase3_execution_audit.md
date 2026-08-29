# Phase 3 — Execution Path Audit (read-only)

**Status:** audit only. No source files were modified to produce this document.
**Scope reminder:** the runtime uses a physical paged KV cache with a
*contiguous-gather bridge* into stock Hugging Face attention. It is **NOT**
in-kernel PagedAttention. Nothing in this audit claims otherwise.

This document traces the *actual* code path as of the current working tree, not
Phase 1B's summary. Every claim below cites a concrete file and function.

---

## 0. Component ownership map (as implemented)

| Concern | Concrete owner | File |
|---|---|---|
| HTTP intake, auth, SSE, non-stream aggregation | `app` (FastAPI) | `src/api/app.py` |
| Client SDK | `InfernaClient` | `src/client/sdk.py` |
| Sequence data model + state machine | `Sequence`, `SequenceState`, `SamplingParams` | `src/scheduler/request.py` |
| Admission accounting (integers only) | `KVCacheManager` | `src/kv_cache/manager.py` |
| Admission policy | `FIFOPolicy` / SJF / fairness | `src/scheduler/policy.py` |
| Batch composition + evict loop | `Scheduler` | `src/scheduler/scheduler.py` |
| Step loop (the "batcher"/driver) | `WorkerLoop` | `src/engine/worker.py` |
| Model load, batched prefill/decode, KV bridge | `InferenceEngine` | `src/engine/engine.py` |
| **Physical KV tensor storage (source of truth)** | `PagedKVCache` | `src/kv_cache/paged_cache.py` |
| Sampling | `sample_token` | `src/engine/sampling.py` |
| Metrics registry + recorders | `exporter` | `src/metrics/exporter.py` |
| Structural runtime interface | `ModelRuntime` (Protocol) | `src/engine/runtime.py` |

**Key ownership finding:** there is a deliberate split — the **Scheduler owns
integer admission accounting (`KVCacheManager`), never tensors**; the
**Engine owns the physical KV tensors (`PagedKVCache`)**. They are reconciled
via the `on_evict` callback wired in `app.get_worker()`
(`scheduler.on_evict = engine.evict_kv_cache`).

---

## 1. Stage-by-stage trace

### Stage A — Request intake (API / SDK)
* **Impl:** `POST /generate` → `app.generate()`; SDK `InfernaClient.generate/generate_stream`.
* **Owner:** API layer (asyncio event loop).
* **Contract:** in = `GenerateRequest{prompt, max_tokens, temperature, top_p, stream}`; out = `GenerateResponse` (non-stream) or SSE token stream.
* **Actions:** validates `max_tokens`/prompt length, backpressure via `scheduler.pending_queue_depth() >= QUEUE_MAX_DEPTH` → HTTP 429, tokenizes prompt (`engine.tokenize`), builds a `Sequence` with a `uuid4` id, registers an `asyncio.Queue` for its tokens, then `scheduler.submit(sequence)`.
* **Tensors/shapes/dtype/device:** none at this stage (token ids are Python `list[int]`).
* **Per-seq vs batched:** per-request (one coroutine per HTTP request).
* **CPU/GPU:** N/A (pure control plane).
* **Copies/allocs:** token-id list only.
* **Sync points:** `asyncio.Queue` between the event loop and the worker thread; `worker.register_sequence` / `unregister_sequence`.
* **PagedKVCache/DynamicCache interaction:** none directly.
* **Bottleneck/limitation:** non-streaming path waits on a 120s per-event timeout; tokenization happens on the event-loop thread (blocking call inside async handler) — minor, not the batching path.

### Stage B — Admission (Scheduler + policy)
* **Impl:** `Scheduler.step()` (`src/scheduler/scheduler.py`), `FIFOPolicy.select_admissions()`.
* **Owner:** Scheduler (holds `threading.Lock`).
* **Contract:** `step()` → `list[Sequence]` (the active batch). Evicts finished/failed first, frees their **accounting** pages + calls `on_evict(seq.id)`; then admits from `_pending` via policy up to `max_batch_size` and capacity.
* **Allocation here:** `kv_manager.allocate(seq.id, pages_needed)` where `pages_needed = seq.estimated_pages_needed(block_size)` (≥1). **This is integer accounting only** — no tensors.
* **Per-seq vs batched:** operates on the whole batch set per step.
* **CPU/GPU:** N/A.
* **Sync points:** `Scheduler._lock` guards `_pending` and `_active_batch`.
* **Interaction with physical cache:** indirect. The Scheduler does **not** call `PagedKVCache.allocate`. Physical allocation happens later in the worker/engine (see Stage E). On evict it triggers `engine.evict_kv_cache` via `on_evict`.
* **Limitation:** **two capacity models exist** — `KVCacheManager` (admission) and `PagedKVCache` (real). They are sized from the same env vars in `app.py` (`TOTAL_KV_PAGES`, `BLOCK_SIZE`) but are **not the same object** and can drift if configured inconsistently (e.g. tests construct them with independent sizes). Admission decisions are made against the accounting copy, not the real free-block count.

### Stage C — Batch formation / step driver ("batcher")
* **Impl:** `WorkerLoop._step()` / `.step_once()` (`src/engine/worker.py`).
* **Owner:** worker thread (single background thread, `daemon=True`).
* **Contract:** pulls `batch = scheduler.step()`, partitions into `to_prefill` (state `PREFILLING`) and `to_decode` (state `DECODING`), runs **one** `engine.prefill(to_prefill)` and **one** `engine.decode_step(to_decode)` per step, emits `TokenEvent`s, records a `StepEvent`.
* **Physical allocation trigger:** before prefill, for each new seq: `if not paged_cache.has_sequence(seq.id): paged_cache.allocate(seq.id, 0)` — creates an empty block table; real blocks are added lazily on append.
* **Per-seq vs batched:** batched — one prefill call + one decode call per step regardless of N.
* **Sync points:** `self._event_loop.call_soon_threadsafe(queue.put_nowait, event)` marshals token events back to the async loop.
* **Instrumentation:** `StepEvent{step, prefill_ids, decode_ids, active_ids, kv_utilization}` appended to a bounded `deque(maxlen=10000)`. Generated from real membership, not hard-coded (see `test_continuous_batching.py`).
* **Limitation:** `StepEvent` does **not** currently record *newly admitted* ids, *completed* ids, or *blocks allocated/released* this step (Phase 3 Step 5 wants these). `kv_utilization` is captured but per-step alloc/free deltas are not.

### Stage D — Model runtime interface
* **Impl:** `ModelRuntime` Protocol (`src/engine/runtime.py`); satisfied structurally by `InferenceEngine`.
* **Owner:** Engine.
* **Contract:** `load`, `is_loaded`, `device`, `tokenize`, `decode_tokens`, `prefill`, `prefill_logits`, `decode_step`, `paged_cache`, `evict_kv_cache`, `clear_kv_caches`.
* **Finding:** this is a clean, minimal, already-existing runtime contract. It is a `runtime_checkable` Protocol, not a base class — no rewrite needed; Phase 3 Step 2 can extend/formalize batch input/output types around it without breaking it.

### Stage E — KV block allocation (physical)
* **Impl:** `PagedKVCache.allocate` / `ensure_capacity` (`src/kv_cache/paged_cache.py`); invoked from `WorkerLoop._step` (empty table) and lazily from `PagedKVCache.append` via `ensure_capacity`.
* **Owner:** Engine's `PagedKVCache` (guarded by `threading.RLock`).
* **Contract:** `allocate(seq_id, n_blocks) -> list[int]`; `ensure_capacity(seq_id, n_tokens)` grows to `ceil(n_tokens/block_size)` blocks; raises `PagedKVCacheError` on exhaustion.
* **Tensors:** physical storage pre-allocated at `load()`: per layer, K and V each `zeros(num_blocks, block_size, num_heads, head_dim)`.
* **dtype/device:** `dtype = next(model.parameters()).dtype`; `device = engine.device` (model's device). CPU today; CUDA-capable by construction (tensors created with `device=self.device`).
* **Dims source:** `InferenceEngine._model_dims()` reads `num_hidden_layers`/`n_layer`, `num_key_value_heads` (falls back to attention heads → GQA-aware), `head_dim` or `hidden/n_heads`. Not hard-coded.
* **Per-seq vs batched:** per-sequence block tables; storage pool is shared.
* **Copies/allocs:** storage allocated **once**; allocation just moves integer ids between a free list and block tables + a reverse-owner map.
* **Limitation:** admission (Stage B) uses `KVCacheManager` free-page count, but the authoritative free-block count is in `PagedKVCache`. If `MAX_BATCH_SIZE`/capacity are mis-set, admission could admit a sequence the physical pool can't grow for; the engine would then raise `PagedKVCacheError` mid-step (caught → sequence marked failed + evicted). Not a leak, but the two counters are not unified.

### Stage F — KV block writes (append)
* **Impl:** `InferenceEngine._store_new_kv()` → `PagedKVCache.append()`.
* **Owner:** Engine writes into `PagedKVCache`.
* **Contract:** after each forward pass, `_store_new_kv(seq_id, past, batch_row, start, length)` slices the model's returned KV for **only the new tokens** of one batch row, reshapes per layer to `(num_new, heads, dim)`, and `append`s. `append` writes each token into `k_blocks[layer][block_id, slot]`.
* **Tensor shapes:** model cache normalized via `_cache_to_layer_list` to per-layer `(batch, heads, seq, dim)`; sliced row `[batch_row, :, start:start+length, :]` → permute → `(num_new, heads, dim)`.
* **Per-seq vs batched:** the forward pass is batched, but the **write-back loop is per-sequence** (`for b, seq in enumerate(sequences): _store_new_kv(...)`), and inside `append` there is a **per-token Python loop** writing one slot at a time.
* **Copies/allocs:** `.contiguous()` after permute allocates a small new-token tensor per layer per sequence; per-token slot assignment copies into pre-allocated storage.
* **Sync points:** `PagedKVCache._lock` (RLock) for the whole append.
* **Bottleneck:** the per-token Python write loop in `append()` and the per-sequence write-back loop are the main CPU-side overheads. Correct, but O(tokens×layers) Python-level copies. This is a performance concern for later (Step 11 forbids perf claims now), not a correctness bug.

### Stage G — KV block gather (contiguous bridge)
* **Impl:** `PagedKVCache.gather()` → assembled by `InferenceEngine._assemble_batched_cache()` into a `DynamicCache`.
* **Owner:** Engine reads from `PagedKVCache`, builds a transient `DynamicCache`.
* **Contract:** `gather(seq_id)` returns per-layer `(heads, seq_len, dim)` gathered from physical slots (exactly `sequence_length` tokens, no phantom padding). `_assemble_batched_cache(sequences, pad_to)` builds per-layer `(bsz, heads, pad_to, dim)` **left-padded** tensors and wraps them via `DynamicCache.from_legacy_cache`.
* **Tensor shapes/dtype/device:** matches physical cache dtype/device; batched context length `pad_to = max(ctx_lens)`.
* **Per-seq vs batched:** gather is per-sequence; assembly stacks into one batched cache.
* **Copies/allocs:** **this is the heaviest allocation/copy site.** Every decode step allocates fresh `(bsz, heads, pad_to, dim)` K and V tensors per layer and copies each sequence's gathered KV into its left-padded row. `gather()` itself does a per-token Python loop building lists then `torch.stack`.
* **DynamicCache interaction:** the `DynamicCache` is **transient** — built each step, fed to the model, discarded. Physical blocks remain the source of truth.
* **Limitation (architectural, documented):** this contiguous re-gather every step is exactly the cost an in-kernel PagedAttention kernel would avoid. It is the defining limitation of the current design and is already documented in `architecture.md §11.3`.

### Stage H — Model invocation
* **Impl:** `InferenceEngine._run_prefill()` (prefill) and `InferenceEngine.decode_step()` (decode).
* **Prefill:** builds left-padded `input_ids (bsz, max_len)`, `attention_mask`, explicit `position_ids` (real tokens 0..len-1), then **ONE** `self.model(input_ids=..., attention_mask=..., position_ids=..., use_cache=True)`.
* **Decode:** builds `input_ids (bsz, 1)` (each seq's last token), `attention_mask (bsz, pad_to+1)`, `position_ids (bsz,1)` = each seq's context length, `past = _assemble_batched_cache(...)`, then **ONE** `self.model(..., past_key_values=past, use_cache=True)`.
* **Per-seq vs batched:** **genuinely batched — one `self.model(...)` call for the whole batch in both prefill and decode.** See §2 for the explicit verification.
* **CPU/GPU:** device-agnostic (tensors created on `self.device`).
* **Sync points:** `torch.no_grad()`.

### Stage I — Sampling
* **Impl:** `sample_token(logits, temperature, top_p)` (`src/engine/sampling.py`).
* **Contract:** greedy (`argmax`) when `temperature < 1e-8`, else temperature scale → softmax → top-p nucleus filter → `multinomial`. Returns `int` token id.
* **Per-seq vs batched:** **per-sequence** — `decode_step` splits `outputs.logits[b, -1, :]` and calls `sample_token` per sequence with that sequence's own params. This is correct isolation, not a batched-forward violation.
* **Tensor shapes:** input `(vocab,)` per sequence.
* **Limitation:** sampling loops per sequence in Python (fine for correctness; vectorized sampling is a later optimization).

### Stage J — Sequence completion
* **Impl:** `WorkerLoop._step()` decode branch: on EOS (`token_id == tokenizer.eos_token_id`) → `seq.mark_finished()`; on `seq.reached_max_tokens()` → `mark_finished()` with `finish_reason="length"`; else `seq.append_token` + token event.
* **Owner:** worker thread mutates `Sequence` state; API coroutine consumes events.
* **Limitation:** completion is detected on the step **after** producing the token; the finished sequence stays in `_active_batch` until the **next** `scheduler.step()` evicts it. Correct, but there is a one-step lag between finish and physical release.

### Stage K — Physical block release
* **Impl:** `Scheduler.step()` evict path → `kv_manager.free(seq.id)` (accounting) + `on_evict(seq.id)` → `engine.evict_kv_cache(seq.id)` → `PagedKVCache.free(seq.id)` (physical). Also error paths in `WorkerLoop._step` call `engine.evict_kv_cache` directly on prefill/decode exceptions.
* **Contract:** `free` returns blocks to the pool, clears ownership, idempotent (double-free safe). Reuse cannot expose prior state (verified by Phase 2 tests).
* **Sync points:** `PagedKVCache._lock`.
* **Limitation / gap:** on the **normal completion** path, physical release depends on the sequence being evicted by a later `scheduler.step()`. If a client disconnects, the API `finally` blocks only `unregister_sequence` — they do **not** cancel the sequence in the scheduler, so a disconnected in-flight sequence keeps running to completion (then frees). There is **no explicit cancellation API** wired from the API layer to the scheduler/engine today. This is the main memory-lifecycle gap for Phase 3 Step 6.

---

## 2. Explicit verification: one batched forward pass, not per-sequence calls

**Claim to verify:** the runtime does NOT implement batching as
`for seq in sequences: model(seq)`.

**Evidence from source (`src/engine/engine.py`):**
* `_run_prefill()` contains exactly one `self.model(input_ids=..., attention_mask=..., position_ids=..., use_cache=True)` call, over a `(bsz, max_len)` batched, left-padded input. The only per-sequence loops are (a) building the padded input rows and (b) writing back KV — neither invokes the model.
* `decode_step()` contains exactly one `self.model(input_ids=..., attention_mask=..., position_ids=..., past_key_values=past, use_cache=True)` call, over `(bsz, 1)` input with a batched assembled cache. Per-sequence loops only build inputs, write back KV, and sample.

**Evidence from tests (already passing):**
* `tests/unit/test_batched_inference.py::test_batched_forward_is_single_pass`.
* `tests/unit/test_batched_matrix_phase1b.py::test_matrix_forward_call_counting_instrumentation` — monkeypatches the model and asserts exactly **1** forward call for a 3-sequence prefill and **1** for a decode step, with batch dim == 3.

**Conclusion:** the genuine batched execution path **already exists and is
already verified**. Phase 3 Step 3 is therefore *verification + hardening +
instrumentation*, **not** a rewrite of the forward pass. The anti-pattern the
mandate warns about is **not present**.

---

## 3. Where each numbered event happens (mandate Step 1 checklist)

| # | Event | Location |
|---|---|---|
| 1 | Sequences enter | `app.generate()` → `Sequence(...)` → `scheduler.submit()` |
| 2 | Sequences admitted | `Scheduler.step()` (policy `select_admissions`, `kv_manager.allocate`, `mark_prefilling`) |
| 3 | Batches formed | `WorkerLoop._step()` (`to_prefill`/`to_decode` partition) |
| 4 | KV blocks allocated | empty table in `WorkerLoop._step`; real blocks in `PagedKVCache.ensure_capacity` via `append` |
| 5 | KV blocks written | `InferenceEngine._store_new_kv` → `PagedKVCache.append` |
| 6 | KV blocks gathered | `PagedKVCache.gather` → `InferenceEngine._assemble_batched_cache` |
| 7 | Model invoked | `InferenceEngine._run_prefill` / `decode_step` (one `self.model(...)` each) |
| 8 | Tokens sampled | `decode_step` → `sample_token` (per sequence) |
| 9 | Sequences finish | `WorkerLoop._step` decode branch (`mark_finished`) |
| 10 | Physical blocks released | `Scheduler.step` evict → `on_evict` → `engine.evict_kv_cache` → `PagedKVCache.free` (and error paths in `WorkerLoop`) |

---

## 4. Observability inventory (for Step 8)

`src/metrics/exporter.py` already defines a **single** custom Prometheus
registry with: `active_batch_size`, `queue_depth`, `gpu_memory_used_mb`,
`kv_cache_utilization`, `kv_pages_allocated`, `kv_pages_free`, TTFT/TPOT/total
latency histograms (fixed buckets), `requests_total{status}`,
`tokens_generated_total`, plus recorders `record_first_token`,
`record_completion`, gauge setters. `/metrics` in `app.py` prefers the **real**
`PagedKVCache` for KV numbers and only reports GPU memory when CUDA is present.

**Gaps for Step 8:** `record_request_start` is a no-op; there is no
`requests_total{status="rejected"}` increment on 429/400; no
`allocation_failures` counter; no per-decode-step batch-size observation from
the worker; recorders are defined but **not currently called from the worker
loop** on first-token/completion (the API path computes TTFT locally but does
not feed the histograms). So metrics infrastructure exists and is single/unified
— it is under-wired, not missing.

---

## 5. Main architectural findings

1. **Batched forward pass is real and verified** — no per-sequence model-call
   anti-pattern. Do not rewrite it.
2. **Physical paged KV cache is the source of truth**; `DynamicCache` is a
   transient per-step contiguous view. Single source of truth already holds.
3. **Two capacity models coexist** (`KVCacheManager` accounting vs `PagedKVCache`
   real). They are not unified; admission decides against the accounting copy.
4. **Continuous batching works** and is proven from real `StepEvent` logs, but
   the event schema lacks admitted/completed/alloc/free deltas.
5. **The gather/assemble step is the dominant copy/alloc site** and the defining
   (documented) limitation vs in-kernel PagedAttention.
6. **No explicit cancellation path** from API → scheduler/engine; client
   disconnect does not free in-flight work early.
7. **Metrics are unified but under-wired** (recorders defined, not all called).
8. **Concurrency:** one worker thread mutates runtime state; `Scheduler` and
   `PagedKVCache` each hold their own lock. No cross-object lock ordering issues
   observed because the worker is single-threaded. The reverse-owner map in
   `PagedKVCache` already prevents duplicate block ownership.

---

## 6. Gaps Phase 3 should address (proposed, no code yet)

* **G1 (Step 2):** formalize a single typed runtime contract for batch
  input/output and KV/position/stop/sampling state, wrapping (not duplicating)
  `Sequence` + `PagedKVCache`. Keep `Sequence` as the one state object.
* **G2 (Step 5):** extend `StepEvent` to record `admitted_ids`, `completed_ids`,
  `blocks_allocated`, `blocks_released`, `kv_utilization` from real state.
* **G3 (Step 6):** add explicit sequence **cancellation** and guaranteed
  physical-block release on completion/cancel/exception/rejection; failure-path
  tests proving zero block leaks.
* **G4 (Step 8):** wire the existing recorders + add `rejected` and
  `allocation_failure` counters and per-step batch-size observation. No second
  metrics system.
* **G5 (Step 3/4):** add instrumentation + tests that prove batch membership and
  simultaneous output-correctness + physical-ownership under fragmentation and
  reuse (extends Phase 2 evidence into the live worker loop).
* **G6 (Step 7):** document + test that two sequences cannot acquire the same
  physical block (already structurally true via free list + reverse map); add a
  concurrent alloc/release stress test on CPU.

---

## 7. Already correct — DO NOT rewrite

* `InferenceEngine._run_prefill` / `decode_step` — genuine single batched pass.
* `PagedKVCache` storage, allocation, gather, ownership, reuse safety (Phase 2).
* `Sequence` state machine — the single sequence-state representation.
* `ModelRuntime` Protocol — clean minimal interface; extend, don't replace.
* `WorkerLoop` continuous-batching loop + real `StepEvent` instrumentation.
* `Scheduler` evict→`on_evict`→physical-free wiring.
* Single Prometheus registry in `exporter.py`.
* Per-sequence sampling isolation in `decode_step`.

These are validated by the existing (green) Phase 1A/1B/2 suites and must be
preserved.
