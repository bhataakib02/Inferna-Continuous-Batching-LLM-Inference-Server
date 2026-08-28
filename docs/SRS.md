# Software Requirements Specification (SRS)
## Project: Continuous-Batching LLM Inference Server

**Document version:** 1.0
**Date:** August 26, 2026
**Author:** [Your Name]
**Status:** Draft for implementation

---

## 1. Introduction

### 1.1 Purpose
This document specifies the functional and non-functional requirements for a self-built LLM inference serving engine. The system implements continuous (in-flight) request batching, a paged key-value (KV) cache, and quantized inference for open-weights transformer language models. This SRS is the authoritative reference for what the system must do, how it will be measured, and what "done" means at each phase, so that implementation, testing, and benchmarking stay consistent with the portfolio goals: technical depth, measurable engineering results, and defensibility in a technical interview.

### 1.2 Scope
The system, referred to throughout as **Inferna** (working name — rename freely), is a standalone HTTP/gRPC service that:
- Loads an open-weights causal language model (e.g., Llama-3.2-3B, Mistral-7B, or smaller depending on available hardware).
- Accepts text-generation requests from clients.
- Batches concurrent requests dynamically at the token level (continuous batching), rather than waiting for a fixed batch to complete.
- Manages GPU memory for the KV cache using a paged allocation strategy to avoid fragmentation and over-allocation.
- Supports quantized inference (INT8/INT4) as a configurable mode.
- Exposes metrics for latency, throughput, and resource utilization.
- Is benchmarked against a naive baseline (batch-of-1 serving) and, where feasible, against a reference implementation (vLLM or Hugging Face TGI) on identical hardware.

Out of scope for v1: training/fine-tuning, multi-node distributed serving, non-causal-LM model families (e.g., diffusion models), and a production-grade auth/billing system (a minimal API-key check is in scope; full multi-tenant billing is not).

### 1.3 Definitions, Acronyms, Abbreviations
| Term | Definition |
|---|---|
| KV cache | Key/value tensors cached per-token during autoregressive generation to avoid recomputation |
| Continuous batching | Scheduling strategy where requests join/leave an active batch at arbitrary token steps, rather than at fixed batch boundaries |
| Paging | Allocating KV cache memory in fixed-size, non-contiguous blocks ("pages") referenced by a lookup table, analogous to OS virtual memory paging |
| TTFT | Time to first token |
| TPOT | Time per output token (after the first) |
| p50/p90/p99 | 50th/90th/99th percentile latency |
| RPS | Requests per second |
| Prefill | The forward pass over the input prompt before generation begins |
| Decode | The token-by-token generation phase after prefill |

### 1.4 References
- vLLM: "Efficient Memory Management for Large Language Model Serving with PagedAttention" (Kwon et al., 2023)
- Hugging Face Transformers documentation
- NVIDIA TensorRT-LLM documentation (for optimization phase reference)

### 1.5 Overview
Section 2 gives an overall product description. Section 3 specifies functional requirements. Section 4 specifies non-functional requirements. Section 5 covers system architecture. Section 6 covers data requirements. Section 7 covers external interfaces. Section 8 covers the evaluation/benchmarking methodology and acceptance criteria. Section 9 covers phased delivery, mapped to the roadmap already agreed. Section 10 covers risks and assumptions.

---

## 2. Overall Description

### 2.1 Product Perspective
Inferna is a standalone system, not a modification of an existing serving framework. It is built from primitives (PyTorch, CUDA/Python memory management, an HTTP framework) to demonstrate original systems engineering rather than configuration of an existing tool. It may optionally use Hugging Face `transformers` for model loading and tokenization, but the batching scheduler, KV-cache manager, and request lifecycle are original code.

### 2.2 Product Functions (summary)
1. Load and serve a specified open-weights causal LM.
2. Accept generation requests (prompt, max tokens, sampling parameters) via HTTP API.
3. Queue and schedule requests using continuous batching.
4. Allocate and free KV-cache memory using a paged strategy.
5. Stream generated tokens back to the client incrementally.
6. Support configurable quantization modes.
7. Emit Prometheus-compatible metrics.
8. Provide a benchmarking harness (load generator + report generator).
9. Support LoRA adapter hot-swapping (Phase 8).
10. Support SLA-tiered request prioritization (Phase 8).

### 2.3 User Classes and Characteristics
- **API client (primary)**: a program or script sending generation requests. Assumed to be a competent developer familiar with REST/gRPC and streaming responses.
- **Operator (you, in the demo role)**: deploys, configures, monitors, and benchmarks the system.
- **Interviewer/evaluator (secondary, non-runtime user)**: reads the README, benchmark report, and design docs to assess engineering quality. Documentation is treated as a first-class deliverable, not an afterthought.

### 2.4 Operating Environment
- Linux host (Ubuntu 22.04/24.04 recommended).
- NVIDIA GPU with CUDA 12.x, minimum 16GB VRAM recommended for a 7B model at reasonable batch sizes; a smaller model (1B–3B) is acceptable on 8–12GB VRAM.
- Python 3.11+.
- Docker for packaging and deployment (Phase 6).
- Prometheus + Grafana for monitoring (Phase 7), deployable via Docker Compose alongside the server.

### 2.5 Design and Implementation Constraints
- Must run on a single GPU (multi-GPU tensor parallelism is explicitly out of scope for v1; noted as a stretch goal only if Project B, the distributed training framework, produces reusable primitives).
- Must not depend on vLLM or TGI internals for the batching/KV-cache logic — those are reference baselines only, imported separately for comparison, never as implementation dependencies of Inferna itself.
- Token streaming must use Server-Sent Events (SSE) or HTTP chunked transfer, not a custom binary protocol, for client compatibility.
- All benchmark results must be reproducible from a checked-in script with a documented hardware spec.

### 2.6 Assumptions and Dependencies
- Cloud GPU rental (e.g., RunPod, Lambda Labs, or a local GPU) is available for development and benchmarking.
- The chosen base model's weights are downloadable and licensed for this use (e.g., Llama 3.2 under Meta's license, or a fully open model like Mistral/Qwen if licensing friction is a concern).
- vLLM can be installed on the same hardware for a fair head-to-head comparison in Phase 4.

---

## 3. Functional Requirements

Each requirement has an ID for traceability to test cases and benchmark results.

### 3.1 Model Serving
- **FR-1**: The system shall load a specified Hugging Face model checkpoint at startup and report load time and memory footprint.
- **FR-2**: The system shall expose a `POST /generate` endpoint accepting `{prompt: string, max_tokens: int, temperature: float, top_p: float, stream: bool}`.
- **FR-3**: The system shall support streaming responses (token-by-token) when `stream: true`, and a single JSON response with full text when `stream: false`.
- **FR-4**: The system shall validate request parameters and return HTTP 400 with a descriptive error for invalid input (e.g., `max_tokens` exceeding a configured maximum).

### 3.2 Request Scheduling / Continuous Batching
- **FR-5**: The system shall maintain an internal queue of pending requests and admit new requests into an in-progress batch at any decode step, not only at batch boundaries.
- **FR-6**: The system shall remove a request from the active batch immediately upon completion (EOS token generated, or `max_tokens` reached) and free its resources without waiting for other requests in the batch to finish.
- **FR-7**: The system shall support a configurable maximum batch size (by request count and/or by total token budget).
- **FR-8**: The scheduler shall be pluggable — at minimum, a FIFO policy shall be implemented in Phase 2, and a research scheduling policy (Phase 9) shall be swappable via configuration without code changes to the core engine.

### 3.3 KV-Cache Management
- **FR-9**: The system shall allocate KV-cache memory in fixed-size pages (block size configurable, default suggestion 16 tokens per block).
- **FR-10**: The system shall maintain a block table mapping each active sequence to its allocated (possibly non-contiguous) pages.
- **FR-11**: The system shall free pages belonging to a completed or evicted sequence and make them available for reuse within the same process lifetime.
- **FR-12**: The system shall reject or queue (configurable) new requests when insufficient KV-cache memory is available, rather than crashing or silently truncating.

### 3.4 Quantization
- **FR-13**: The system shall support loading the base model in FP16/BF16 (default) and, as a configurable alternate mode, INT8 and INT4 quantized weights.
- **FR-14**: The system shall report perplexity (or another agreed accuracy proxy) on a fixed evaluation set for each quantization mode, so accuracy-retention can be reported alongside performance numbers.

### 3.5 Multi-Adapter Serving (Phase 8)
- **FR-15**: The system shall support loading one or more LoRA adapters on top of the base model and routing a request to a specified adapter via a request field (`adapter: string`).
- **FR-16**: Adapter swapping shall not require reloading the base model weights.

### 3.6 Observability
- **FR-17**: The system shall expose a `/metrics` endpoint in Prometheus text format including at minimum: active batch size, queue depth, GPU memory used, tokens/sec (rolling window), and per-request latency histogram.
- **FR-18**: The system shall log, per request, a structured record containing: request ID, arrival time, first-token time, completion time, prompt length, output length, and whether it was queued or admitted immediately.

### 3.7 Benchmarking Harness
- **FR-19**: The system shall include a load-generation script capable of producing configurable request-arrival patterns (constant rate, Poisson) with configurable prompt/output length distributions.
- **FR-20**: The benchmarking harness shall produce a report (CSV + generated plots) containing throughput, TTFT, TPOT, and percentile latencies for a given run, tagged with a run ID and configuration for reproducibility.

---

## 4. Non-Functional Requirements

### 4.1 Performance
- **NFR-1**: Under a load of N concurrent requests (N to be determined per available hardware in Phase 4), the system shall achieve strictly higher throughput (tokens/sec) than the Phase 1 naive batch-of-1 baseline, with the improvement factor reported and reproducible.
- **NFR-2**: p99 TTFT under moderate load (defined in the benchmark plan) shall be within a documented, justified margin of the vLLM reference implementation on the same hardware — the target is not necessarily to beat vLLM, but to characterize and explain any gap.
- **NFR-3**: Memory utilization (KV-cache pages in use vs. allocated) shall be reported; page fragmentation/waste shall be measured and minimized relative to a naive contiguous-allocation baseline.

### 4.2 Reliability
- **NFR-4**: The system shall not crash on out-of-memory conditions; it shall gracefully reject or queue the offending request and continue serving other active requests.
- **NFR-5**: The system shall recover to a serving-ready state after a restart within a documented, bounded time (model reload time).

### 4.3 Security
- **NFR-6**: The API shall require a static API key (header-based) for all non-health-check endpoints, configurable via environment variable.
- **NFR-7**: Input prompts shall be length-capped and sanitized against basic injection into internal logging/formatting paths.
- **NFR-8**: The system shall not log full prompt/response content at default log level (privacy hygiene); verbose logging shall be an explicit opt-in flag.

### 4.4 Maintainability / Code Quality
- **NFR-9**: Core modules (scheduler, KV-cache manager, engine) shall have unit test coverage for their primary logic branches (admission, eviction, page allocation/free, batch composition).
- **NFR-10**: The codebase shall pass a linter (ruff or flake8) and a type checker (mypy) in CI.

### 4.5 Deployability
- **NFR-11**: The system shall be fully runnable via a single `docker compose up` command including the server and monitoring stack.
- **NFR-12**: Cold-start time (container start to first successful request) shall be measured and reported.

### 4.6 Observability
- **NFR-13**: All metrics in FR-17 shall update at a resolution sufficient to observe behavior during a load-test spike (sub-second scrape interval acceptable at 1–5s).

---

## 5. System Architecture

### 5.1 High-Level Components
```
                ┌─────────────────────┐
Client ───HTTP─▶│   API Layer          │  FastAPI: validation, auth, SSE streaming
                └─────────┬────────────┘
                          │
                ┌─────────▼────────────┐
                │   Scheduler           │  Admission control, continuous-batch composition,
                │                       │  request queue, pluggable scheduling policy
                └─────────┬────────────┘
                          │
                ┌─────────▼────────────┐
                │   Inference Engine    │  Model forward pass (prefill + decode),
                │                       │  batch execution, sampling
                └─────────┬────────────┘
                          │
                ┌─────────▼────────────┐
                │   KV-Cache Manager    │  Page allocation table, block eviction/reuse,
                │                       │  memory-pressure admission signals to Scheduler
                └───────────────────────┘

                ┌───────────────────────┐
                │   Metrics Exporter     │  Prometheus endpoint, structured request logs
                └───────────────────────┘
```

### 5.2 Component Responsibilities
- **API Layer**: request validation, auth, translating HTTP requests into internal `Request` objects, streaming tokens back as they're produced.
- **Scheduler**: owns the pending queue and the currently active batch; decides, at every decode step, which requests to admit, continue, or evict; enforces batch-size and token-budget limits; queries the KV-Cache Manager before admitting a request.
- **Inference Engine**: executes model forward passes for the current batch (prefill for newly admitted requests, decode step for in-progress ones), applies sampling (temperature/top-p), returns next-token predictions per sequence.
- **KV-Cache Manager**: owns the page table; allocates pages to sequences on demand as they grow; frees pages on completion; reports available capacity to the Scheduler.
- **Metrics Exporter**: pulls state from the Scheduler/Engine each scrape interval; maintains latency histograms fed by the API layer's per-request timestamps.

### 5.3 Data Flow (single request lifecycle)
1. Client sends `POST /generate` → API Layer validates and creates a `Request` object with a unique ID.
2. Request enters the Scheduler's pending queue.
3. At the next scheduling step, if capacity allows (checked against KV-Cache Manager), the request is admitted: its prompt undergoes prefill.
4. The request now participates in the decode loop alongside other active requests, one step per iteration.
5. Each generated token is pushed to the API layer, which streams it to the client (if `stream: true`).
6. On EOS or `max_tokens`, the request is marked complete; the Scheduler evicts it and the KV-Cache Manager frees its pages.
7. Metrics for the full request lifecycle (TTFT, TPOT, total latency) are recorded.

### 5.4 Concurrency Model
- Single inference-engine "worker loop" running the batched forward pass continuously (this is the core of continuous batching — there's no fixed "batch complete" barrier).
- API layer runs asynchronously (asyncio) and communicates with the worker loop via thread-safe queues, so request intake and token streaming don't block the GPU compute loop.

---

## 6. Data Requirements

### 6.1 Model Data
- Base model weights: a specified open-weights checkpoint, downloaded once and cached locally; version/commit hash recorded in config for reproducibility.
- Quantized weight variants: generated artifacts (INT8/INT4), stored separately with a manifest recording quantization method and calibration set used.

### 6.2 Evaluation Data
- A fixed prompt set (mix of short/medium/long prompts, at least 200 examples) for perplexity/accuracy-retention evaluation across quantization modes.
- A fixed benchmark workload specification (arrival-rate distribution, prompt/output length distribution) used consistently across all benchmark runs so results are comparable across phases.

### 6.3 Logs and Metrics Retention
- Per-request structured logs (JSON lines) retained locally for the duration of each benchmark run; raw logs from each reported benchmark shall be checked into the repository under `benchmarks/results/<run_id>/`.
- Prometheus metrics: short-term retention (default Prometheus config) sufficient for live dashboard viewing and screenshot/video capture during demos.

---

## 7. External Interface Requirements

### 7.1 API Endpoints
| Method | Path | Description |
|---|---|---|
| POST | `/generate` | Submit a generation request; supports streaming |
| GET | `/health` | Liveness/readiness check |
| GET | `/metrics` | Prometheus metrics |
| GET | `/models` | List loaded base model and available adapters (Phase 8) |
| POST | `/adapters/{name}/load` | Hot-load a LoRA adapter (Phase 8) |

### 7.2 Request/Response Schema (core endpoint)
**Request**
```json
{
  "prompt": "string",
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "stream": true,
  "adapter": null
}
```
**Response (non-streaming)**
```json
{
  "request_id": "uuid",
  "text": "generated text",
  "finish_reason": "eos | length | error",
  "prompt_tokens": 42,
  "completion_tokens": 128,
  "ttft_ms": 85,
  "total_latency_ms": 1420
}
```
**Response (streaming, SSE)**: a sequence of `data: {"token": "...", "index": N}` events terminated by `data: [DONE]`.

### 7.3 Client SDK (minimal)
A thin Python client wrapping the HTTP API with a `generate()` function supporting both blocking and streaming/generator usage, shipped in `src/client/`.

---

## 8. Evaluation Methodology and Acceptance Criteria

### 8.1 Benchmark Configurations
1. **Baseline**: batch size 1, no continuous batching, FP16.
2. **Static batching**: fixed batch size (e.g., 8), FP16.
3. **Continuous batching**: dynamic admission, FP16.
4. **Continuous batching + quantization**: INT8 and INT4 variants.
5. **Reference comparison**: vLLM (or TGI) on identical hardware and workload spec.

### 8.2 Metrics Reported for Every Configuration
- Throughput: tokens/sec (aggregate across all concurrent requests).
- TTFT: p50/p90/p99.
- TPOT: p50/p90/p99.
- GPU memory utilization (peak and steady-state).
- Accuracy proxy (perplexity or task accuracy) for quantized variants, relative to FP16.
- Cost estimate: $ per 1M tokens generated, given the cloud GPU's hourly rate.

### 8.3 Acceptance Criteria (per phase — abbreviated; full criteria in Section 9)
- Phase 2 complete when static batching demonstrably outperforms Phase 1 baseline on throughput, with numbers checked into `benchmarks/results/`.
- Phase 3 complete when continuous batching demonstrably outperforms static batching at equal or better p99 latency under a Poisson-arrival workload, and the KV-cache page table passes unit tests for allocation/free correctness under concurrent sequence admission/eviction.
- Phase 4 complete when a full benchmark report exists comparing all configurations in 8.1, including the vLLM reference, with an honest written explanation of any performance gap.
- Phase 5 complete when a quantized configuration shows a measured memory and/or throughput improvement with a quantified accuracy cost.

### 8.4 Statistical Rigor
- Each benchmark configuration shall be run a minimum of 3 times; reported latency percentiles shall note run-to-run variance, not a single-run number, to avoid the "suspiciously clean single number" credibility problem identified in the earlier project review.

---

## 9. Phased Delivery (mapped to the agreed roadmap)

| Phase | Deliverable | Primary FR/NFR covered | Exit criteria |
|---|---|---|---|
| 1 — MVP | Single-request serving endpoint | FR-1, FR-2, FR-3 | Endpoint returns correct generations; baseline latency recorded |
| 2 — Core engineering | Static batching, request queue | FR-4, FR-7 | Throughput improves over Phase 1 at batch size >1 |
| 3 — AI/ML core | Continuous batching + paged KV-cache | FR-5, FR-6, FR-9–12 | Continuous batching outperforms static batching at matched or better p99 |
| 4 — Evaluation | Full benchmark suite + vLLM comparison | FR-19, FR-20, NFR-2 | Reproducible report with all configs from 8.1 |
| 5 — Optimization | Quantization support | FR-13, FR-14 | Documented latency/memory gain with accuracy cost |
| 6 — Deployment | Dockerized deployment | NFR-11, NFR-12 | `docker compose up` works end-to-end; cold-start measured |
| 7 — Monitoring | Prometheus + Grafana | FR-17, FR-18, NFR-13 | Live dashboard during a load test, captured on video |
| 8 — Advanced features | LoRA multi-adapter serving, SLA tiers | FR-15, FR-16 | Adapter swap without base-model reload, measured swap latency |
| 9 — Research contribution | Novel scheduling policy experiment | FR-8 | Written report with a real (possibly negative) result vs. FIFO baseline, statistically supported |

---

## 10. Risks and Assumptions

| Risk | Impact | Mitigation |
|---|---|---|
| No access to sufficient GPU memory for a 7B model | Can't hit realistic batch sizes | Fall back to a 1B–3B model; report results with hardware constraints stated explicitly, not hidden |
| vLLM comparison shows Inferna far behind | Could look like a "failed" project if framed wrong | Frame Phase 4 as a rigorous performance *characterization*, not a competition; an honest, well-explained gap is itself a strong interview story |
| Continuous batching implementation has subtle correctness bugs (token misalignment across evicted/admitted sequences) | Silent generation-quality degradation | NFR-9 unit tests specifically targeting page table correctness under concurrent admission/eviction; a correctness eval (perplexity sanity check) after every scheduler change |
| Scope creep into replicating all of vLLM's features | Timeline blown, shallow execution of core pieces | Strict adherence to Section 3 scope; Phase 8/9 features are explicitly secondary to Phases 1–5 |
| Cloud GPU cost overruns during extended load testing | Budget risk | Use spot/preemptible instances for load testing; cap benchmark run durations; local smaller-GPU dev loop before cloud runs |

---

## 11. Traceability Note
Every functional requirement (FR-#) and non-functional requirement (NFR-#) in this document should map to at least one benchmark metric (Section 8.2) or unit test (NFR-9) before that requirement is marked complete in the project tracker. This traceability is what will let you answer, credibly, any interview question of the form "how do you know X works?" with a specific test or measurement rather than an assertion.
