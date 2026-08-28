# API Reference — Inferna

Base URL (local): `http://localhost:8000`
Auth: `Authorization: Bearer <API_KEY>` header on all endpoints except `/health`.

---

## POST /generate
Submit a text-generation request.

**Request body**
```json
{
  "prompt": "string, required",
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "stream": true,
  "adapter": null
}
```

| Field | Type | Default | Notes |
|---|---|---|---|
| `prompt` | string | required | Capped at `MAX_PROMPT_TOKENS` (see `CONFIGURATION.md`) |
| `max_tokens` | int | 256 | Capped at `MAX_OUTPUT_TOKENS` |
| `temperature` | float | 0.7 | 0.0 = greedy |
| `top_p` | float | 0.9 | Nucleus sampling threshold |
| `stream` | bool | true | SSE stream vs. single JSON response |
| `adapter` | string\|null | null | LoRA adapter name (Phase 8 feature); null = base model |

**Non-streaming response — `200 OK`**
```json
{
  "request_id": "a1b2c3",
  "text": "Paris.",
  "finish_reason": "eos",
  "prompt_tokens": 7,
  "completion_tokens": 3,
  "ttft_ms": 84.2,
  "total_latency_ms": 210.5
}
```

**Streaming response — `200 OK`, `text/event-stream`**
```
data: {"token": "Paris", "index": 0}

data: {"token": ".", "index": 1}

data: [DONE]
```

**Error responses**
| Status | Cause |
|---|---|
| 400 | Invalid parameters (e.g., `max_tokens` exceeds configured max) |
| 401 | Missing/invalid API key |
| 429 | Server at capacity; request would be queued indefinitely under current load-shedding policy |
| 500 | Unexpected server error (see `docs/TROUBLESHOOTING.md`) |

---

## GET /health
Liveness/readiness probe. No auth required.

**Response — `200 OK`**
```json
{ "status": "ok", "model_loaded": true, "uptime_s": 3421.7 }
```

---

## GET /metrics
Prometheus-formatted metrics. See `docs/MONITORING.md` for the full metric catalog.

**Response** — `text/plain`, Prometheus exposition format.

---

## GET /models
Lists the loaded base model, the active LoRA adapter (if any), and adapter
directories discoverable under `ADAPTER_DIR`.

**Response — `200 OK`**
```json
{ "base_model": "meta-llama/Llama-3.2-3B", "adapters": ["support-tone-v1"], "active_adapter": null }
```

---

## POST /adapters/{name}/load
Loads and activates a **single** LoRA adapter onto the base model via PEFT.

> **Scope (honest):** this activates one adapter for subsequent requests. There
> is **no** per-request multi-adapter routing (that is not implemented). If the
> `peft` package is not installed, this endpoint returns **501** rather than
> pretending the adapter loaded.

**Response — `200 OK`** (peft installed, adapter valid)
```json
{ "adapter": "support-tone-v1", "active": true, "load_time_ms": 340.1 }
```
**`404`** if the adapter directory is missing · **`501`** if `peft` is not
installed · **`500`** if loading fails.

---

## POST /adapters/unload
Detaches any active LoRA adapter, restoring the base model.

**Response — `200 OK`**
```json
{ "active_adapter": null }
```

---


## Client SDK
A thin Python wrapper is provided in `src/client/sdk.py`:
```python
from inferna_client import InfernaClient

client = InfernaClient(base_url="http://localhost:8000", api_key="...")

# blocking
text = client.generate(prompt="The capital of France is", max_tokens=16)

# streaming
for token in client.generate_stream(prompt="Tell me a fact about", max_tokens=64):
    print(token, end="", flush=True)
```

## Versioning
This API is unversioned during initial development (pre-1.0). Once Phase 6 (deployment) is complete, breaking changes will be introduced under `/v1/...` paths and the old paths deprecated with a documented sunset window.
