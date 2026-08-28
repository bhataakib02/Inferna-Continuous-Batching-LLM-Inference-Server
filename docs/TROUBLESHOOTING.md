# Troubleshooting — Inferna

## Server won't start

**"CUDA out of memory" on load**
- Cause: `MODEL_PATH` too large for available VRAM at the requested `QUANTIZATION`.
- Fix: switch to a smaller model, or set `QUANTIZATION=int8`/`int4`, or reduce `TOTAL_KV_PAGES` override.

**`/health` never reports `model_loaded: true`**
- Check startup logs for a stack trace during model load (bad `MODEL_PATH`, missing HF auth token for gated models, disk space for the download).
- Confirm `MODEL_PATH` matches an accessible Hugging Face repo or local path.

## Requests hang or time out

**Requests sit in the pending queue and never get admitted**
- Check `inferna_kv_cache_utilization` — if pinned near 1.0, the KV cache is fully allocated and stuck sequences aren't completing (possible bug: generation not hitting EOS — check `max_tokens` isn't set absurdly high, and check the model's EOS token ID is configured correctly for the specific checkpoint).
- Check `inferna_queue_depth` against `QUEUE_MAX_DEPTH` — if at the cap, new requests are being rejected (429), not hanging; verify from the client side which error you're actually seeing.

**Streaming client receives no tokens**
- Confirm `stream: true` in the request body.
- Confirm the client is reading the response as SSE, not attempting to parse the whole body as one JSON object.
- Check for a reverse proxy buffering the response (common gotcha — some proxies buffer by default and need explicit "no buffering" config for SSE).

## Incorrect / degraded generation quality

**Output looks fine at batch size 1 but degrades under continuous batching**
- This is the specific correctness risk flagged in `SRS §10`. Run the perplexity sanity check (`docs/TESTING.md §4`) against the fixed eval set immediately.
- Likely causes: a page-table indexing bug (wrong pages read for a sequence — check `KVCacheManager` unit tests are passing), or sequences' KV entries bleeding into each other across pages (check page allocation isolation).

**Quantized model perplexity much worse than expected**
- Confirm the quantization calibration set (if using GPTQ/AWQ) is representative of your evaluation domain — a mismatched calibration set is the most common cause of unexpectedly bad quantized accuracy.
- Compare against published benchmarks for the same model/quantization method as a sanity check before assuming your implementation is at fault.

## Benchmarking issues

**vLLM comparison numbers look implausibly different**
- Re-check the fair-comparison checklist in `docs/BENCHMARKING.md §7` — same weights, same hardware, same workload spec, no other GPU workload running concurrently (a background process stealing GPU cycles is a very common source of misleading benchmark results).

**High run-to-run variance**
- Confirm no other process is sharing the GPU during benchmark runs.
- Confirm the workload seed is fixed (`--seed`) so variance is coming from the system under test, not from a different randomized workload each run.

## Docker / deployment issues

**`docker compose up` fails with a GPU-related error**
- Confirm the NVIDIA Container Toolkit is installed on the host and `--gpus all` (or the Compose GPU reservation equivalent) is correctly configured.

**Container starts but Prometheus shows no data**
- Confirm `prometheus.yml`'s scrape target matches the `inferna-server` service name/port inside the Docker network (not `localhost`, which won't resolve correctly between containers).

## Where to look next
- `docs/MONITORING.md` for the full metric catalog to narrow down which component is misbehaving.
- `docs/design.md` for the intended behavior of the Scheduler/KV-Cache Manager to compare against observed behavior.
- Structured request logs (`docs/MONITORING.md §4`) for per-request timing breakdowns when a specific request is misbehaving.
