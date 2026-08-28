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
└── grafana                 # dashboard, provisioned from monitoring/dashboard.json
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
