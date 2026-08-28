# Monitoring & Observability — Inferna

## 1. Metric Catalog (`/metrics`, Prometheus format)

| Metric | Type | Labels | Description |
|---|---|---|---|
| `inferna_active_batch_size` | Gauge | — | Current number of sequences in the active batch |
| `inferna_queue_depth` | Gauge | — | Current pending queue length |
| `inferna_gpu_memory_used_mb` | Gauge | — | Current GPU memory in use |
| `inferna_kv_cache_utilization` | Gauge | — | Fraction of KV-cache pages allocated (0.0–1.0) |
| `inferna_kv_cache_fragmentation` | Gauge | — | Estimated internal fragmentation (design.md §1.5) |
| `inferna_ttft_ms` | Histogram | `quantization` | Time-to-first-token distribution |
| `inferna_tpot_ms` | Histogram | `quantization` | Time-per-output-token distribution |
| `inferna_total_latency_ms` | Histogram | `quantization` | End-to-end request latency |
| `inferna_requests_total` | Counter | `status` (`completed`\|`failed`\|`rejected`) | Total requests by outcome |
| `inferna_tokens_generated_total` | Counter | — | Cumulative tokens generated (throughput derivable) |

Histogram bucket boundaries are fixed per `design.md §5` (not framework defaults) to resolve the latency range actually observed in benchmarking.

## 2. Grafana Dashboard (`monitoring/grafana/dashboards/dashboard.json`, auto-provisioned)
Panels:
1. **Throughput** — tokens/sec, rolling 1-min window.
2. **Latency percentiles** — p50/p90/p99 for TTFT and TPOT, two separate panels (per `design.md §5`'s rationale for not conflating them).
3. **Batch size & queue depth over time** — shows admission/eviction behavior live during a load test; this is the panel that visually demonstrates continuous batching working (batch size fluctuates smoothly rather than stepping at fixed intervals like static batching would).
4. **GPU memory & KV-cache utilization** — shows paging behavior; a flat, high utilization line with low fragmentation is the target signature.
5. **Request outcomes** — completed/failed/rejected counts, for spotting backpressure kicking in.

## 3. Alerting Rules (`monitoring/prometheus/alerts.yml`, optional but included for completeness)
| Alert | Condition | Rationale |
|---|---|---|
| `HighQueueDepth` | `inferna_queue_depth > QUEUE_MAX_DEPTH * 0.8` for 1m | Early warning before requests start getting rejected |
| `HighFragmentation` | `inferna_kv_cache_fragmentation > 0.3` for 5m | Signals paging strategy may need block-size tuning |
| `ElevatedP99Latency` | `p99(inferna_total_latency_ms) > <baseline * 2>` for 2m | Regression detection during/after deploys |

## 4. Structured Request Logs (`metrics/logger.py`)
One JSON line per completed request:
```json
{
  "request_id": "a1b2c3",
  "arrival_time": "...",
  "first_token_time": "...",
  "completion_time": "...",
  "prompt_tokens": 42,
  "completion_tokens": 128,
  "admitted_immediately": true,
  "outcome": "completed"
}
```
No prompt/response text by default (NFR-8) — only length/timing metadata. Enable `VERBOSE_LOGGING=true` only in local debugging, never in a deployed environment.

## 5. What to Capture for the Portfolio Demo
- A screen recording of the Grafana dashboard live during a load test (per `docs/DEMO.md`) — this is one of the single most convincing pieces of evidence that the system does what it claims, and is cheap to produce.
- A before/after screenshot comparing static-batching vs. continuous-batching dashboards under the same load, side by side.

## 6. Log Retention
Local development: unbounded (rotate manually). Deployed: recommend a simple log-rotation policy (e.g., `logrotate` or Docker's built-in log driver limits) — full log-aggregation infrastructure (ELK/Loki) is explicitly out of scope for v1, noted as a production-hardening item rather than a gap being hidden.
