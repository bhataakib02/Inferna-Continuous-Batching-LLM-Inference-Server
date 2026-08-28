# System Architecture — Inferna (Continuous-Batching LLM Inference Server)

**Version:** 1.0 | **Companion docs:** `design.md`, `functions.md`, `agents.md`

---

## 1. Purpose of This Document
This document describes *how the system is structured* — its components, their boundaries, how they communicate, how it's deployed, and how it scales and fails. `design.md` goes one level deeper into the algorithms inside each component (KV-cache paging, scheduling policy). `functions.md` documents concrete module/function signatures. `agents.md` documents the internal runtime actors and their state machines/communication protocol.

---

## 2. Architectural Style
Inferna is a **single-process, single-GPU, actor-like pipeline**: a small number of long-lived internal components ("agents" — see `agents.md`) communicate via thread-safe queues rather than direct function calls, so that request intake (I/O-bound) never blocks the GPU compute loop (compute-bound). This is deliberately *not* a microservices architecture for v1 — splitting into separate processes/services is a documented stretch goal for a distributed extension (see §8), not a v1 requirement.

Guiding principles:
1. **The GPU compute loop is never blocked by I/O.** Networking, auth, and serialization live entirely in the async API layer.
2. **Every resource (KV-cache pages, batch slots) is explicitly owned by one component.** No two components mutate the same state; ownership boundaries map directly to module boundaries.
3. **Nothing is unbounded.** Queue depth, batch size, and memory are all capped and the caps are enforced at admission time, not discovered via OOM crashes.

---

## 3. Component Diagram

```
                              ┌────────────────────────────┐
                              │        Client(s)            │
                              └──────────────┬───────────────┘
                                             │ HTTP/SSE
                              ┌──────────────▼───────────────┐
                              │   API Layer (FastAPI, async)  │
                              │   - request validation         │
                              │   - auth (API key)             │
                              │   - SSE token streaming         │
                              └──────────────┬───────────────┘
                                  in: Request │  out: token stream
                              ┌──────────────▼───────────────┐
                              │   Scheduler                    │
                              │   - pending queue               │
                              │   - admission control            │
                              │   - active-batch composition      │
                              │   - pluggable scheduling policy    │
                              └──────┬─────────────────┬─────────┘
                          admit/evict│                 │capacity query
                              ┌──────▼──────┐   ┌───────▼────────────┐
                              │  Inference   │   │  KV-Cache Manager   │
                              │  Engine      │◀──▶  - page table         │
                              │  - prefill    │   │  - alloc/free pages   │
                              │  - decode     │   │  - capacity reporting  │
                              │  - sampling    │   └────────────────────┘
                              └──────┬──────┘
                                     │ per-step tokens + metrics events
                              ┌──────▼──────────────────────┐
                              │   Metrics Exporter            │
                              │   - Prometheus /metrics        │
                              │   - structured request logs      │
                              └───────────────────────────────┘
```

## 4. Component Boundaries and Ownership

| Component | Owns | Never touches |
|---|---|---|
| API Layer | HTTP/SSE connections, request validation, auth | GPU memory, model weights, batch composition |
| Scheduler | Pending queue, active-batch membership, admission decisions | Raw tensors, page table internals (queries KV-Cache Manager via its public interface only) |
| Inference Engine | Model weights, forward pass execution, sampling | The pending queue, HTTP layer |
| KV-Cache Manager | Page table, physical KV-cache tensor memory | Scheduling policy, request semantics (it only knows about sequence IDs and token counts) |
| Metrics Exporter | Prometheus registry, log sink | Any mutable system state (read-only observer) |

This strict ownership model is what makes NFR-9 (unit-testability) achievable — each component can be tested in isolation with mocked neighbors.

---

## 5. Process and Concurrency Architecture

- **One process**, multiple concurrency domains:
  - An `asyncio` event loop handles all HTTP/SSE I/O (API Layer).
  - A dedicated **worker thread** (or process, if GIL contention proves significant — decided empirically in Phase 3) runs the Scheduler + Inference Engine's synchronous step loop: `while true: batch = scheduler.step(); engine.forward(batch); scheduler.update(results)`.
  - Communication between the async layer and the worker loop is via `queue.Queue` (thread-safe) in both directions: requests in, token events out.
- This mirrors how real serving engines separate the "control plane" (HTTP, scheduling decisions) from the "data plane" (GPU compute), and is a specific, defensible design decision to be ready to explain in an interview.

---

## 6. Deployment Architecture

### 6.1 Development
- Single GPU cloud instance (RunPod/Lambda) or local workstation GPU.
- Server run directly with `uvicorn` for fast iteration.

### 6.2 Packaged Deployment (Phase 6)
```
docker-compose.yml
├── inferna-server        # the inference server container (CUDA base image)
├── prometheus             # scrapes /metrics every 5s
└── grafana                 # dashboard, provisioned from monitoring/grafana/dashboards/dashboard.json
```
- `inferna-server` built from an NVIDIA CUDA base image with PyTorch installed; model weights mounted as a volume (not baked into the image, to keep image size sane and avoid re-pushing images on every model swap).
- Config (model path, quantization mode, batch limits, API key) injected via environment variables, documented in `.env.example`.

### 6.3 Network / Data Flow at Deployment
```
Internet/LAN ──▶ [reverse proxy / direct] ──▶ inferna-server:8000
                                                    │
                                                    ├──▶ /generate (client traffic)
                                                    └──▶ /metrics ◀── prometheus:9090 (scrape)
                                                                          │
                                                                    grafana:3000 (dashboards)
```

---

## 7. Scalability Considerations (v1 boundaries, explicitly stated)
- v1 is **single-GPU, single-node**. Scaling within that boundary is entirely about maximizing GPU utilization via better batching/paging — that's the whole point of the project.
- Documented, *not implemented*, path to horizontal scale: a stateless API-layer replica set behind a load balancer, each pointing at its own single-GPU Inferna instance, with a router that load-balances by current queue depth (read from `/metrics`). This is called out explicitly in `design.md §7` as future work so an interviewer sees you understand the boundary of what you built vs. what production scale requires.

---

## 8. Failure Modes and Resilience

| Failure | Detection | Response |
|---|---|---|
| GPU OOM on admission | KV-Cache Manager capacity check fails before allocation | Scheduler queues or rejects (HTTP 429) the request; active batch is unaffected |
| Model forward pass throws (e.g., malformed input edge case) | Exception in Inference Engine's step | The offending sequence is marked failed and evicted; other sequences in the batch continue — a single bad request must not take down the batch |
| Worker loop crash | Watchdog heartbeat via `/health` | Container restart policy (Docker `restart: on-failure`); documented recovery time measured per NFR-5 |
| Client disconnects mid-stream | SSE connection closed | Scheduler evicts the sequence and frees its pages promptly (no zombie sequences holding memory) |

---

## 9. Security Architecture
- API key required via `Authorization: Bearer <key>` header on all endpoints except `/health`.
- No prompt/response content logged at default verbosity (see NFR-8); structured logs contain only lengths, timings, and request IDs by default.
- Model weight files mounted read-only into the container.

---

## 10. What This Architecture Deliberately Does Not Do (and why)
- **No multi-GPU tensor parallelism in v1** — added complexity that would dilute focus on the batching/paging contribution, which is the core of this project. Documented as an extension, not silently omitted.
- **No custom CUDA kernels in v1** — Phase 5's optimization work uses existing quantization libraries (bitsandbytes/AWQ) rather than hand-written kernels, to keep scope realistic; a hand-written fused kernel is a valid Phase 9 stretch experiment if time allows, not a baseline requirement.



---

## 11. Implementation Status & Actual Data Path (authoritative)

This section describes what the code **actually does** as of the current commit,
using explicit status labels. Where §3–§10 describe intent, this section is the
source of truth.

### 11.1 Status summary

| Capability | Status | Notes |
|---|---|---|
| Batched prefill (one forward pass over N prompts) | **IMPLEMENTED** | Left-padded batch + explicit `position_ids`; verified byte-identical to single-sequence greedy. |
| Batched decode (one forward pass over N sequences) | **IMPLEMENTED** | One model call per step for the whole active batch; per-sequence logits split + per-sequence sampling. |
| Physical paged KV cache | **IMPLEMENTED (with documented limitation)** | Real pre-allocated K/V blocks + block tables; see §11.3. |
| Continuous batching (join/leave mid-flight) | **IMPLEMENTED** | Verified from runtime instrumentation (`StepEvent` log). |
| Scheduler policies (FIFO / SJF / fairness) | **IMPLEMENTED** | Evaluated by `benchmarks/scheduler_experiment.py`. |
| Quantization INT8 / INT4 | **PARTIAL / BLOCKED BY HARDWARE** | Code + hardware gating present; real load requires CUDA + bitsandbytes. |
| LoRA adapter serving | **PARTIAL** | Genuine *single*-adapter PEFT load/unload when `peft` installed; **no** per-request multi-adapter routing. |
| GPU performance benchmarks | **BLOCKED BY HARDWARE** | Harness ready; refuses to fabricate results on CPU. |
| vLLM comparison | **BLOCKED BY HARDWARE** | Harness ready and CUDA-gated. |

### 11.2 Actual execution data path

```mermaid
flowchart TD
    C[Client] -->|HTTP / SSE| API[API Layer FastAPI async]
    API -->|submit Sequence| SCHED[Scheduler pending queue + admission]
    SCHED -->|capacity check| KVM[KVCacheManager admission accounting]
    SCHED -->|active batch| W[WorkerLoop step loop]
    W -->|PREFILLING seqs| PF[Engine.prefill ONE batched forward]
    W -->|DECODING seqs| DEC[Engine.decode_step ONE batched forward]
    PF -->|write new-token KV| PKV[PagedKVCache physical blocks]
    DEC -->|gather per-seq KV| PKV
    DEC -->|split logits| SAMP[Per-sequence sampling]
    SAMP -->|token events| API
    W -->|on evict| PKV
    W -->|StepEvent log| MET[Metrics / instrumentation]
```

### 11.3 Paged KV cache — exact scope and limitation (HONEST)

`PagedKVCache` (`src/kv_cache/paged_cache.py`) owns **real** pre-allocated K/V
tensors of shape `(num_blocks, block_size, num_heads, head_dim)` per layer.
Each sequence has a block table mapping its logical token positions to physical
block slots. `append()` writes real KV tensors into the correct physical slots;
`gather()` reconstructs a contiguous per-sequence view. Allocation, release,
reuse, exhaustion, partial final blocks, bounds checking, double-free and
use-after-free protection are all implemented and unit-tested.

**Limitation, stated plainly:** stock Hugging Face models expect a *contiguous*
per-layer KV tensor at attention time. They do not expose a block-table hook
into their attention kernels. Therefore, before each forward pass, the engine
**gathers** each sequence's physical blocks into a contiguous (left-padded)
tensor to feed HF attention. This is a real physical paging layer with a
contiguous-gather bridge — it is **NOT** vLLM-style in-kernel PagedAttention,
and this project does not claim to be. The gather step costs memory-bandwidth
that a custom paged-attention kernel would avoid; that kernel is explicitly out
of scope.

### 11.4 KV ownership correction

§3/§4 describe the KV-Cache Manager as owning physical KV tensor memory. In the
current implementation, ownership is split for clarity:
* **`PagedKVCache`** (owned by the Inference Engine) owns the physical K/V
  tensors and block tables.
* **`KVCacheManager`** (owned by the Scheduler) owns admission-time page
  *accounting* (how many pages a candidate needs, capacity checks). It does not
  hold tensors.

When the Scheduler evicts a finished sequence it frees its accounting pages and
invokes an `on_evict` callback that releases the sequence's physical blocks in
the engine's `PagedKVCache`, so the two stay consistent.
