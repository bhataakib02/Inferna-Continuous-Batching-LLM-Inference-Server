# Design Document — Inferna

**Version:** 1.0 | **Companion docs:** `architecture.md`, `functions.md`, `agents.md`

This document goes inside the components defined in `architecture.md`: the algorithms, data structures, and specific design decisions (with alternatives considered and rejected). This is the document an interviewer is most likely to probe line-by-line.

---

## 1. KV-Cache Paging Design

### 1.1 Problem
Naive KV-cache allocation reserves a contiguous tensor sized for the *maximum possible* sequence length per request. This wastes memory for short sequences and fragments memory as sequences of different lengths are allocated/freed — the exact problem that limits naive batch sizes.

### 1.2 Design
- The KV cache for the whole model is a single large pre-allocated tensor pool, divided into fixed-size **pages** (a page = KV entries for `BLOCK_SIZE` tokens, e.g., 16, across all layers/heads for one sequence).
- A **page table** (`Dict[sequence_id, List[page_id]]`) maps each active sequence to the ordered list of physical pages holding its KV history. Pages need not be physically contiguous.
- A **free list** tracks unallocated page IDs.
- **Allocation**: when a sequence needs to grow past its current last page's capacity (every `BLOCK_SIZE` tokens), pop a page ID from the free list and append it to that sequence's page-table entry. If the free list is empty, allocation fails and the Scheduler is signaled (this sequence cannot proceed this step — see §2.3 backpressure).
- **Deallocation**: on sequence completion or eviction, all its page IDs are returned to the free list in one operation.
- **Lookup during attention**: the attention kernel/forward pass gathers KV entries via the page table (an indirection layer) rather than assuming contiguous memory — this is the mechanical core of "paged attention."

### 1.3 Alternatives Considered
| Alternative | Rejected because |
|---|---|
| Per-sequence contiguous pre-allocation at max length | Wastes memory badly for short sequences; the entire motivation for this project's core contribution |
| Dynamic tensor resizing (grow the KV tensor per sequence as needed) | Causes memory fragmentation and expensive reallocation/copy on every growth step |
| Fixed global batch with padding | This is exactly "static batching" (Phase 2 baseline) — known to underutilize GPU for variable-length sequences, which is precisely the problem Phase 3 solves |

### 1.4 Data Structure
```python
@dataclass
class Page:
    page_id: int
    # physical tensor slice reference, not copied

class KVCacheManager:
    def __init__(self, total_pages: int, block_size: int):
        self.free_pages: list[int] = list(range(total_pages))
        self.page_table: dict[str, list[int]] = {}   # sequence_id -> page_ids
        self.block_size = block_size

    def can_allocate(self, n_pages: int) -> bool: ...
    def allocate(self, sequence_id: str, n_pages: int) -> list[int]: ...
    def free(self, sequence_id: str) -> None: ...
    def utilization(self) -> float: ...
```

### 1.5 Correctness Invariants (to be enforced by unit tests, per NFR-9)
- A page ID is never present in both the free list and any sequence's page-table entry simultaneously.
- The total pages referenced across all page-table entries plus the free list always equals `total_pages`.
- `free()` is idempotent-safe: calling it twice on the same sequence ID does not double-free pages (guard with a check).

---

## 2. Continuous Batching Scheduler Design

### 2.1 Problem
Static batching waits for the entire batch to reach a shared stopping point before admitting new requests, which idles the GPU for sequences that finished early and delays new requests unnecessarily.

### 2.2 Design — Step Loop
Each engine "step" processes one decode iteration for every sequence currently in the active batch, plus performs prefill for any newly admitted sequences that step.

```python
def scheduler_step(self):
    # 1. Evict completed sequences from the previous step, freeing their pages
    for seq in self.active_batch:
        if seq.is_finished():
            self.kv_manager.free(seq.id)
            self.active_batch.remove(seq)
            self.emit_completion_metrics(seq)

    # 2. Admit new sequences from the pending queue while capacity allows
    while self.pending_queue and len(self.active_batch) < self.max_batch_size:
        candidate = self.pending_queue.peek()
        n_pages_needed = estimate_pages(candidate.prompt_len, self.block_size)
        if self.kv_manager.can_allocate(n_pages_needed):
            candidate = self.pending_queue.pop()
            self.kv_manager.allocate(candidate.id, n_pages_needed)
            self.active_batch.append(candidate)
        else:
            break  # not enough memory right now; try again next step

    # 3. Execute one forward step (prefill for new admits + decode for in-progress)
    return self.active_batch
```

### 2.3 Backpressure
When the KV-Cache Manager reports insufficient free pages, the Scheduler simply does not admit further requests that step — it does not error out. This naturally throttles admission to match available memory, and is a clean, testable behavior (unit test: fill memory to capacity, assert the next admission attempt is deferred, not rejected, and that it succeeds once a page frees up).

### 2.4 Scheduling Policy — Pluggable Interface
```python
class SchedulingPolicy(Protocol):
    def select_admissions(self, pending: list[Request], capacity_pages: int) -> list[Request]: ...
```
- **FIFO (Phase 2/3 default)**: admit in arrival order until capacity is exhausted.
- **Phase 9 research policy candidate**: shortest-expected-remaining-length first, or a fairness-aware policy that prevents long requests from starving short ones — implemented behind the same interface so swapping policies requires no engine changes. This isolation is itself a design decision worth defending in an interview: it's what makes the Phase 9 experiment a controlled comparison rather than a rewrite.

---

## 3. Batch Execution / Sampling Design
- Prefill and decode are structurally different (prefill processes the full prompt in one forward pass per newly admitted sequence; decode processes exactly one new token per active sequence). v1 design: **decode-priority batching** — every step processes decode for all in-progress sequences together (uniform, efficient), and prefill for newly admitted sequences is batched separately within the same step where GPU capacity allows. This mirrors how vLLM's scheduler treats prefill and decode as distinct sub-batches with different compute profiles, without adopting vLLM's implementation.
- Sampling (temperature, top-p) is applied per-sequence after the shared forward pass, since sampling parameters can differ per request even within the same batch.

---

## 4. Quantization Design
- v1 uses post-training quantization via an existing library (bitsandbytes for INT8, AWQ/GPTQ for INT4) rather than a from-scratch quantization kernel — the project's original-engineering claim rests on the batching/paging system, not on quantization math, which is explicitly noted as "using, not reinventing," in the README to avoid overstating originality.
- Accuracy-retention evaluation (perplexity on a fixed held-out set) is run identically across FP16/INT8/INT4 to produce a clean, comparable Pareto chart — this comparability is itself a design requirement (see `functions.md` for the shared eval harness signature).

---

## 5. Metrics Design
- Latency histograms use fixed, documented bucket boundaries (not framework defaults) chosen to resolve the range of interest (e.g., 10ms–5000ms in log-spaced buckets) so p99 is actually meaningful at the scale being measured.
- TTFT and TPOT are tracked as **separate** histograms, not merged into one "latency" number — this separation is deliberate because they have different causes (TTFT ≈ prefill + queueing time; TPOT ≈ decode step time), and conflating them would hide which part of the system a regression comes from.

---

## 6. Design Decisions Log (decision / alternative / rationale)

| Decision | Alternative considered | Rationale |
|---|---|---|
| Thread-based worker loop, not a separate process | Separate process with IPC | Simpler shared-memory access to the page table and model weights; process separation adds serialization overhead not justified at v1 scale |
| Fixed page block size, not variable | Variable-size pages | Fixed size keeps the free-list allocator O(1) and avoids external fragmentation, at the cost of some internal fragmentation for the last partial page per sequence (measured and reported, not hidden) |
| FIFO default scheduling policy | Priority/shortest-job-first by default | FIFO is the correct, honest baseline for the Phase 4 comparison; introducing a "smarter" default before it's been benchmarked against FIFO would undermine the Phase 9 experiment's validity |
| SSE for streaming, not WebSockets | WebSockets | SSE is simpler, unidirectional (matches the actual use case), and universally supported by HTTP clients without extra libraries |

---

## 7. Documented Future Work (explicitly out of v1 scope)
- Multi-GPU tensor-parallel serving (would require the KV-cache page table to be partitioned across devices — a materially different design, not a small extension).
- Horizontal scaling via a stateless router across multiple single-GPU replicas (see `architecture.md §7`).
- Speculative decoding (draft-model-based token proposal) — noted as a strong Phase 9 candidate if the primary scheduling experiment finishes early.
