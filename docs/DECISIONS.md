# Architecture Decision Records — Inferna

Lightweight ADR log. Each entry: context, decision, alternatives, consequences. This is the single most interview-relevant document in the repo — it's a direct record of *why*, not just *what*.

---

## ADR-001: Build batching/paging from primitives instead of forking vLLM
**Context**: Could have forked vLLM and modified it, which would be faster to get "working."
**Decision**: Build from PyTorch/Python primitives, using vLLM only as a reference implementation for Phase 4 comparison.
**Alternatives considered**: Fork and modify vLLM; wrap vLLM's Python API and add a thin custom layer.
**Consequences**: Slower to reach feature parity, but every line of the batching/paging logic is genuinely understood and defensible in an interview — which is the actual goal of this project. A forked/wrapped version would not demonstrate original systems engineering.

---

## ADR-002: Thread-based worker loop instead of a separate inference process
**Context**: Need to keep the GPU compute loop unblocked by HTTP I/O.
**Decision**: Single process, async API layer + a dedicated worker thread running the synchronous Scheduler/Engine step loop, communicating via thread-safe queues.
**Alternatives considered**: Separate process with IPC (e.g., via shared memory or a message queue like ZeroMQ).
**Consequences**: Simpler shared access to the page table and model weights (same address space); GIL contention between the async event loop and the worker thread is a risk to monitor empirically during Phase 3 — if it becomes a bottleneck, revisit as a process-separation change with a documented follow-up ADR.

---

## ADR-003: Fixed-size KV-cache pages
**Context**: Need an allocation strategy for KV-cache memory that avoids the fragmentation of per-sequence contiguous allocation.
**Decision**: Fixed-size pages (default 16 tokens), free-list allocator, page table per sequence.
**Alternatives considered**: Variable-size pages; per-sequence dynamic tensor resizing.
**Consequences**: O(1) allocation/free; some internal fragmentation in the last partial page per sequence, measured and reported rather than hidden (`design.md §1.5`).

---

## ADR-004: FIFO as the default scheduling policy, not a "smarter" heuristic
**Context**: Tempting to ship a more sophisticated default (e.g., shortest-job-first) to make Phase 4 numbers look better immediately.
**Decision**: FIFO is the default and the Phase 4 benchmark baseline; smarter policies are explicitly deferred to Phase 9 as a *measured* experiment.
**Alternatives considered**: Ship a heuristic policy as default from the start.
**Consequences**: Phase 4's comparison against vLLM is an honest apples-to-apples baseline comparison. Phase 9's policy experiment has a clean, unbiased baseline to beat (or fail to beat, which is also a valid, reportable result).

---

## ADR-005: SSE over WebSockets for token streaming
**Context**: Need to stream tokens to clients as they're generated.
**Decision**: Server-Sent Events (unidirectional, HTTP-native).
**Alternatives considered**: WebSockets.
**Consequences**: Simpler client implementation (no separate protocol library needed), matches the actual data-flow shape (server → client only); loses bidirectional capability, which isn't needed for this use case.

---

## ADR-006: Quantization via existing libraries, not custom kernels, in v1
**Context**: Could pursue maximum originality by writing custom CUDA quantization kernels.
**Decision**: Use bitsandbytes/AWQ/GPTQ for Phase 5; reserve custom kernel work as an optional Phase 9 stretch experiment.
**Alternatives considered**: Hand-written INT4/INT8 quantization and dequantization kernels from scratch.
**Consequences**: Keeps project scope realistic within the timeline; the README/design docs are explicit that quantization is "used, not reinvented," so the originality claim is accurately scoped to the batching/paging system, not overstated.

---

## ADR-007: Single-GPU, single-node scope for v1
**Context**: Multi-GPU tensor parallelism and horizontal scaling are both natural extensions.
**Decision**: Explicitly out of scope for v1; documented as future work in `architecture.md §7/§10`.
**Alternatives considered**: Attempt a minimal multi-GPU version to make the project sound more impressive.
**Consequences**: A smaller, fully-working, deeply-benchmarked single-GPU system is more defensible in an interview than a half-working multi-GPU one — depth over breadth was the explicit tradeoff made here.

---

## Template for New ADRs
```
## ADR-0XX: <short title>
**Context**: what problem/decision point prompted this
**Decision**: what was decided
**Alternatives considered**: what else was on the table
**Consequences**: what this costs and what it buys, stated honestly
```
