# Glossary — Inferna

| Term | Definition |
|---|---|
| **Active batch** | The set of sequences currently being processed together in a single forward pass step |
| **Admission control** | The Scheduler's logic for deciding whether a pending request can be added to the active batch given available capacity |
| **Backpressure** | The system's response to insufficient capacity: deferring admission rather than erroring or crashing |
| **Block size** | The number of tokens' worth of KV entries stored in one page (default 16) |
| **Continuous batching** | Scheduling strategy where requests join/leave the active batch at arbitrary decode steps, not fixed batch boundaries |
| **Decode** | The token-by-token autoregressive generation phase, after prefill |
| **Eviction** | Removing a finished or failed sequence from the active batch and freeing its resources |
| **Fragmentation (internal)** | Wasted capacity within an allocated but partially-filled page |
| **KV cache** | Cached key/value tensors from prior tokens, reused during decode to avoid recomputing attention over the full sequence each step |
| **Page** | A fixed-size unit of KV-cache memory allocation |
| **Page table** | The mapping from a sequence ID to its list of allocated (possibly non-contiguous) pages |
| **Paged attention** | The mechanism of computing attention by gathering KV entries through the page table's indirection rather than assuming contiguous memory |
| **Prefill** | The forward pass over the full input prompt before token-by-token generation begins |
| **Quantization** | Reducing numeric precision of model weights (e.g., FP16 → INT8/INT4) to reduce memory and often increase throughput, at some accuracy cost |
| **RPS** | Requests per second |
| **Scheduling policy** | The pluggable algorithm deciding which pending requests to admit each step (e.g., FIFO) |
| **Static batching** | Fixed-size batches that must all complete before a new batch begins — the baseline this project improves on |
| **TPOT** | Time per output token — average time between successive generated tokens, after the first |
| **TTFT** | Time to first token — latency from request arrival to the first generated token being available |
| **Worker loop** | The dedicated thread running the synchronous Scheduler → Engine step cycle, isolated from the async API layer |
