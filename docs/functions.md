# Function & Module Specification — Inferna

**Version:** 1.0 | **Companion docs:** `architecture.md`, `design.md`, `agents.md`

This document specifies concrete module boundaries and function/method signatures so implementation can begin directly against it. It is the contract each unit test (NFR-9) is written against.

---

## 1. Module Layout

```
src/
├── api/
│   ├── app.py              # FastAPI app, route definitions
│   ├── schemas.py            # Pydantic request/response models
│   └── auth.py                 # API key middleware
├── scheduler/
│   ├── scheduler.py          # Scheduler class, step loop
│   ├── policy.py               # SchedulingPolicy protocol + FIFO impl
│   └── request.py               # Request/Sequence data model + state machine
├── engine/
│   ├── engine.py              # InferenceEngine: forward pass orchestration
│   ├── sampling.py              # temperature/top-p sampling functions
│   └── quantization.py          # quantized-model loading helpers
├── kv_cache/
│   ├── manager.py              # KVCacheManager (design.md §1.4)
│   └── page.py                   # Page dataclass
├── metrics/
│   ├── exporter.py              # Prometheus metrics registry + /metrics route
│   └── logger.py                  # structured per-request JSON logging
└── client/
    └── sdk.py                     # thin Python client
```

---

## 2. API Layer (`api/`)

```python
# api/schemas.py
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    stream: bool = True
    adapter: str | None = None

class GenerateResponse(BaseModel):
    request_id: str
    text: str
    finish_reason: Literal["eos", "length", "error"]
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_latency_ms: float
```

```python
# api/app.py
async def generate(req: GenerateRequest, auth=Depends(verify_api_key)) -> Response:
    """Validates req, submits to Scheduler via the intake queue, and either
    streams SSE events (req.stream=True) or awaits full completion and
    returns a GenerateResponse. Raises HTTPException(400) on invalid params."""

async def health() -> dict:
    """Returns {"status": "ok", "model_loaded": bool, "uptime_s": float}."""

async def metrics() -> Response:
    """Returns Prometheus-formatted metrics text; content-type text/plain."""
```

```python
# api/auth.py
def verify_api_key(authorization: str = Header(...)) -> None:
    """Raises HTTPException(401) if the bearer token doesn't match the
    configured API key. No-op if AUTH_DISABLED=true (dev mode only)."""
```

---

## 3. Scheduler (`scheduler/`)

```python
# scheduler/request.py
class SequenceState(Enum):
    PENDING = "pending"
    PREFILLING = "prefilling"
    DECODING = "decoding"
    FINISHED = "finished"
    FAILED = "failed"

@dataclass
class Sequence:
    id: str
    prompt_tokens: list[int]
    generated_tokens: list[int]
    state: SequenceState
    max_tokens: int
    sampling_params: SamplingParams
    arrival_time: float
    first_token_time: float | None = None

    def is_finished(self) -> bool: ...
    def append_token(self, token_id: int) -> None: ...
```

```python
# scheduler/policy.py
class SchedulingPolicy(Protocol):
    def select_admissions(
        self, pending: list[Sequence], capacity_pages: int, block_size: int
    ) -> list[Sequence]:
        """Returns the subset (in order) of `pending` to admit this step,
        respecting capacity_pages. Must not exceed capacity. Must be a pure
        function of its inputs (no hidden state) so it's independently
        unit-testable and swappable per design.md §2.4."""

class FIFOPolicy:
    def select_admissions(self, pending, capacity_pages, block_size) -> list[Sequence]: ...
```

```python
# scheduler/scheduler.py
class Scheduler:
    def __init__(self, kv_manager: KVCacheManager, policy: SchedulingPolicy, max_batch_size: int): ...

    def submit(self, seq: Sequence) -> None:
        """Adds a new sequence to the pending queue. Thread-safe."""

    def step(self) -> list[Sequence]:
        """Executes one scheduling step per design.md §2.2: evicts finished
        sequences (freeing their pages), admits new sequences up to capacity
        via self.policy, and returns the current active batch for the
        Engine to execute. Must be safe to call in a tight loop."""

    def active_batch_size(self) -> int: ...
    def pending_queue_depth(self) -> int: ...
```

---

## 4. Inference Engine (`engine/`)

```python
# engine/engine.py
class InferenceEngine:
    def __init__(self, model_path: str, quantization: Literal["fp16","int8","int4"] = "fp16"): ...

    def load(self) -> None:
        """Loads model + tokenizer. Records and exposes load_time_s and
        memory_footprint_mb for reporting."""

    def prefill(self, sequences: list[Sequence]) -> None:
        """Runs a forward pass over prompt tokens for newly admitted
        sequences; writes resulting KV entries into their allocated pages
        via the KVCacheManager's page table."""

    def decode_step(self, sequences: list[Sequence]) -> dict[str, int]:
        """Runs one forward pass producing the next token for each active
        sequence. Returns {sequence_id: next_token_id}. Applies sampling
        per sequence via engine/sampling.py using each sequence's own
        SamplingParams."""
```

```python
# engine/sampling.py
def sample_token(logits: Tensor, temperature: float, top_p: float) -> int:
    """Applies temperature scaling then nucleus (top-p) filtering, returns
    a sampled token id. Deterministic given a fixed random seed — required
    for reproducible evaluation runs (SRS §8.4)."""
```

```python
# engine/quantization.py
def load_quantized_model(model_path: str, mode: Literal["int8","int4"]): ...
def evaluate_perplexity(model, eval_set: list[str]) -> float:
    """Shared evaluation function used identically across fp16/int8/int4
    so accuracy-retention numbers (design.md §4) are directly comparable."""
```

---

## 5. KV-Cache Manager (`kv_cache/`)

```python
# kv_cache/manager.py
class KVCacheManager:
    def __init__(self, total_pages: int, block_size: int): ...
    def can_allocate(self, n_pages: int) -> bool: ...
    def allocate(self, sequence_id: str, n_pages: int) -> list[int]: ...
    def free(self, sequence_id: str) -> None: ...
    def utilization(self) -> float:
        """Returns fraction of total_pages currently allocated (0.0-1.0)."""
    def fragmentation_estimate(self) -> float:
        """Returns estimated internal fragmentation: wasted slots in
        partially-filled last pages across all active sequences, as a
        fraction of total allocated capacity. Reported per NFR-3."""
```

---

## 6. Metrics (`metrics/`)

```python
# metrics/exporter.py
def record_request_start(seq: Sequence) -> None: ...
def record_first_token(seq: Sequence) -> None: ...
def record_completion(seq: Sequence) -> None:
    """Updates Prometheus histograms: ttft_ms, tpot_ms, total_latency_ms,
    and increments completed_requests_total counter."""
def current_batch_size_gauge_set(n: int) -> None: ...
def queue_depth_gauge_set(n: int) -> None: ...
def gpu_memory_gauge_set(mb: float) -> None: ...
```

```python
# metrics/logger.py
def log_request_record(seq: Sequence, admitted_immediately: bool) -> None:
    """Writes one structured JSON line per completed request per FR-18.
    Never includes prompt/response text unless VERBOSE_LOGGING=true (NFR-8)."""
```

---

## 7. Benchmarking Harness (`benchmarks/`)

```python
# benchmarks/load_test.py
def generate_workload(
    n_requests: int,
    arrival_pattern: Literal["constant", "poisson"],
    rate_per_sec: float,
    prompt_len_dist: Callable[[], int],
    output_len_dist: Callable[[], int],
) -> list[SimulatedRequest]:
    """Produces a reproducible (seeded) workload spec, saved alongside
    results for FR-19/FR-20 reproducibility."""

def run_load_test(server_url: str, workload: list[SimulatedRequest]) -> BenchmarkReport: ...

def write_report(report: BenchmarkReport, out_dir: str) -> None:
    """Writes results.csv, summary.json, and latency/throughput plots
    (png) to benchmarks/results/<run_id>/, per FR-20."""
```

---

## 8. Client SDK (`client/`)

```python
# client/sdk.py
class InfernaClient:
    def __init__(self, base_url: str, api_key: str): ...
    def generate(self, prompt: str, **kwargs) -> str:
        """Blocking call, returns full text."""
    def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Generator yielding tokens as they arrive via SSE."""
```

---

## 9. Cross-Module Contracts (what must stay true across all implementations)
- `Scheduler.step()` is the **only** place that calls `KVCacheManager.allocate/free` — no other module touches the page table directly (enforced by module boundary + code review checklist, not just convention).
- `SchedulingPolicy.select_admissions` must be a pure function — no I/O, no mutation of `pending` — so Phase 9's policy swap is a drop-in replacement verifiable by the same unit test suite used for `FIFOPolicy`.
- Every function that produces a number reported in the benchmark report (`design.md §5`, `functions.md §7`) must be deterministic given a fixed seed, or must report variance across multiple runs — never a single unseeded number presented as fact.
