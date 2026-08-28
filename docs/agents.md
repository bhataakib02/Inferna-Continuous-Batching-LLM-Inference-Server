# Agents Document — Inferna

**Version:** 1.0 | **Companion docs:** `architecture.md`, `design.md`, `functions.md`

**Note on terminology**: Inferna is not an "AI agent" system in the LLM-tool-use sense — it doesn't have autonomous planning agents calling external tools. This document uses "agent" in the systems-engineering sense from `architecture.md`: the small number of long-lived, independently-responsible runtime components that communicate via message-passing (queues) rather than shared mutable state. Documenting them this way makes each one's responsibilities, inputs, outputs, and failure behavior explicit and independently testable — which is the actual goal, whatever term is used.

---

## 1. Why Document the System This Way
Each "agent" below:
- Owns a distinct piece of state (per `architecture.md §4`'s ownership table).
- Has a well-defined set of inputs it reacts to and outputs it produces.
- Can fail independently without necessarily taking down the others (per `architecture.md §8`).
- Can be unit-tested in isolation by mocking its neighbors' message interfaces.

This is the same discipline used to design real multi-actor systems (event-driven backends, actor frameworks like Akka/Erlang processes, or — not coincidentally — multi-agent AI systems); applying it here is a deliberate, explainable design choice.

---

## 2. Agent: API Gateway

- **Responsibility**: Sole point of contact with external clients. Validates requests, authenticates them, and translates them into internal `Sequence` objects (see `functions.md §3`). Streams results back.
- **Inputs**: HTTP requests (`POST /generate`, `GET /health`, `GET /metrics`).
- **Outputs**: `Sequence` objects pushed onto the Scheduler's intake queue; SSE token events streamed to the originating client connection.
- **State owned**: open client connections, nothing about model or GPU state.
- **Failure behavior**: a malformed request never reaches the Scheduler (rejected with HTTP 400 at this layer). A client disconnecting mid-stream signals the Scheduler to evict that sequence (see Agent: Scheduler, eviction trigger).
- **Never does**: touches GPU memory, model weights, or the page table directly.

---

## 3. Agent: Scheduler

- **Responsibility**: The central coordinator. Owns the pending queue and active-batch membership. Runs the step loop (`design.md §2.2`) that decides, every iteration, which sequences to evict, which to admit, and hands the resulting batch to the Inference Engine.
- **Inputs**: new `Sequence` objects from the API Gateway; capacity signals from the KV-Cache Manager; completion/failure signals from the Inference Engine.
- **Outputs**: the active batch (list of `Sequence`), passed to the Inference Engine each step; eviction notifications to the KV-Cache Manager; per-sequence lifecycle events to the Metrics Agent.
- **State owned**: pending queue, active-batch membership list, current `SchedulingPolicy`.
- **State machine per sequence** (mirrors `SequenceState` in `functions.md §3`):
```
PENDING ──(admitted, capacity available)──▶ PREFILLING
PREFILLING ──(prefill forward pass done)──▶ DECODING
DECODING ──(token == EOS or max_tokens reached)──▶ FINISHED
DECODING/PREFILLING ──(engine error)──▶ FAILED
any state ──(client disconnect)──▶ FINISHED (evicted early, pages freed)
```
- **Failure behavior**: if the Inference Engine reports a forward-pass error for one sequence, the Scheduler marks only that sequence `FAILED` and evicts it — the rest of the active batch continues undisturbed (this is a hard requirement, not an aspiration — see `architecture.md §8`).
- **Never does**: directly manipulates GPU tensors or the physical page table (it queries/commands the KV-Cache Manager through its public interface only).

---

## 4. Agent: Inference Engine

- **Responsibility**: The only agent that touches the model and the GPU compute. Executes prefill and decode forward passes for whatever batch the Scheduler hands it, applies sampling, and reports results.
- **Inputs**: the active batch from the Scheduler each step.
- **Outputs**: next-token predictions per sequence; per-sequence forward-pass timing (for TTFT/TPOT metrics); error signals for sequences that fail during their forward pass.
- **State owned**: model weights (base + any loaded LoRA adapters), the physical KV-cache tensor pool (writes into it, but page *allocation bookkeeping* is owned by the KV-Cache Manager — the Engine writes to pages the Manager has already assigned).
- **Failure behavior**: a CUDA error or malformed tensor shape for one sequence is caught and reported per-sequence, not raised as a process-wide exception — enforced by wrapping each sequence's contribution to the batched forward pass with isolated error handling where the framework allows, and by input validation upstream (API Gateway) to prevent most malformed-input cases from ever reaching this point.
- **Never does**: decides which sequences are in the batch (that's the Scheduler's job) or manages queue admission.

---

## 5. Agent: KV-Cache Manager

- **Responsibility**: The sole owner of physical KV-cache memory and the page table. Answers capacity questions, performs allocation/free, and reports utilization/fragmentation.
- **Inputs**: `can_allocate(n_pages)` and `allocate(sequence_id, n_pages)` calls from the Scheduler; `free(sequence_id)` calls from the Scheduler on eviction.
- **Outputs**: allocation results (page ID lists) to the Scheduler; utilization/fragmentation metrics to the Metrics Agent.
- **State owned**: the free list, the page table, the physical tensor pool.
- **Failure behavior**: never throws on out-of-memory — returns `False`/empty from `can_allocate`, which the Scheduler interprets as backpressure (`design.md §2.3`), not an error condition. This is a deliberate design choice: memory pressure is an expected, routine condition in a serving system, not an exceptional one.
- **Never does**: makes scheduling decisions (it only reports capacity; the Scheduler decides what to do with that information).

---

## 6. Agent: Metrics Collector

- **Responsibility**: Passive observer. Aggregates lifecycle events from the Scheduler (admission, completion) and the Inference Engine (per-token timing) into Prometheus metrics and structured logs.
- **Inputs**: lifecycle events (`record_request_start`, `record_first_token`, `record_completion` — see `functions.md §6`).
- **Outputs**: `/metrics` HTTP endpoint (Prometheus text format); structured JSON log lines per completed request.
- **State owned**: the Prometheus metrics registry (histograms, counters, gauges) and the log sink.
- **Failure behavior**: metrics recording failures must never affect request serving — this agent is wrapped so that a logging/metrics exception is caught and logged internally, never propagated to the Scheduler or Engine's critical path. Observability must not become a reliability liability.
- **Never does**: mutate any state used for scheduling or inference — strictly read-only with respect to the rest of the system.

---

## 7. Agent Communication Summary

| From | To | Message | Sync/Async |
|---|---|---|---|
| API Gateway | Scheduler | new `Sequence` | Async (queue) |
| Scheduler | KV-Cache Manager | `can_allocate`, `allocate`, `free` | Sync (in-process call, fast) |
| Scheduler | Inference Engine | active batch | Sync (direct handoff within worker loop) |
| Inference Engine | Scheduler | next tokens / errors per sequence | Sync (return value) |
| Scheduler | API Gateway | token events (per sequence) | Async (queue, for SSE streaming) |
| Scheduler / Engine | Metrics Collector | lifecycle events | Async (fire-and-forget, non-blocking) |

The two "sync" edges (Scheduler↔KV-Cache Manager, Scheduler↔Engine) are intentionally synchronous and in-process — they're on the hot path of the GPU step loop and message-passing overhead there would be counterproductive. The two "async" edges (API Gateway boundary, Metrics) are intentionally decoupled, because they involve external I/O or must never block the compute loop. This asymmetry is a specific, defensible design decision worth stating explicitly in an interview: **not everything needs to be async — only the parts that touch I/O or would block the critical path.**

---

## 8. Extending This Model (documented, not built in v1)
If Inferna were extended toward multi-node serving (`architecture.md §7`), the natural evolution is: promote the API Gateway and Metrics Collector to genuinely separate processes/services (they're already decoupled via queues, so this is a low-friction change), while the Scheduler↔Engine↔KV-Cache Manager triple stays tightly coupled within a single GPU-owning process, since splitting *those* across a network would reintroduce the exact synchronization cost this design avoided. Noting this boundary explicitly is more valuable, for interview purposes, than actually building it — it shows you understand *why* the coupling exists, not just that it does.
