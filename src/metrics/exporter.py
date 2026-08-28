"""Prometheus metrics registry and recording functions.

Implements FR-17: /metrics endpoint in Prometheus text format with:
active batch size, queue depth, GPU memory, tokens/sec, per-request latency histograms.

Histogram bucket boundaries are fixed per design.md §5 (not framework defaults)
to resolve the latency range actually observed in benchmarking.
"""

from __future__ import annotations

import time

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from ..scheduler.request import Sequence

# ─── Custom registry (avoids polluting global default) ─────────────────────────
REGISTRY = CollectorRegistry()

# ─── Latency buckets (log-spaced, 10ms–10000ms per design.md §5) ──────────────
LATENCY_BUCKETS = (
    10, 20, 30, 50, 75, 100, 150, 200, 300, 500,
    750, 1000, 1500, 2000, 3000, 5000, 7500, 10000,
)

# ─── Metrics ───────────────────────────────────────────────────────────────────

# Gauges
active_batch_size_gauge = Gauge(
    "inferna_active_batch_size",
    "Current number of sequences in the active batch",
    registry=REGISTRY,
)

queue_depth_gauge = Gauge(
    "inferna_queue_depth",
    "Current pending queue length",
    registry=REGISTRY,
)

gpu_memory_gauge = Gauge(
    "inferna_gpu_memory_used_mb",
    "Current GPU memory in use (MB)",
    registry=REGISTRY,
)

kv_cache_utilization_gauge = Gauge(
    "inferna_kv_cache_utilization",
    "Fraction of KV-cache blocks allocated (0.0-1.0), from the physical paged cache",
    registry=REGISTRY,
)

kv_pages_allocated_gauge = Gauge(
    "inferna_kv_pages_allocated",
    "Number of physical KV-cache blocks currently allocated",
    registry=REGISTRY,
)

kv_pages_free_gauge = Gauge(
    "inferna_kv_pages_free",
    "Number of physical KV-cache blocks currently free",
    registry=REGISTRY,
)

# Histograms (separate TTFT and TPOT per design.md §5)
ttft_histogram = Histogram(
    "inferna_ttft_ms",
    "Time-to-first-token distribution (ms)",
    labelnames=["quantization"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)

tpot_histogram = Histogram(
    "inferna_tpot_ms",
    "Time-per-output-token distribution (ms)",
    labelnames=["quantization"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)

total_latency_histogram = Histogram(
    "inferna_total_latency_ms",
    "End-to-end request latency (ms)",
    labelnames=["quantization"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)

# Counters
requests_total = Counter(
    "inferna_requests_total",
    "Total requests by outcome",
    labelnames=["status"],
    registry=REGISTRY,
)

tokens_generated_total = Counter(
    "inferna_tokens_generated_total",
    "Cumulative tokens generated",
    registry=REGISTRY,
)


# ─── Recording functions (called by Scheduler/API layer) ──────────────────────


def record_request_start(seq: Sequence) -> None:
    """Records that a new request has entered the system."""
    # Increment a pending counter or just note arrival — nothing to histogram yet
    pass


def record_first_token(seq: Sequence) -> None:
    """Records the time-to-first-token for a sequence."""
    if seq.first_token_time is not None and seq.arrival_time > 0:
        ttft_ms = (seq.first_token_time - seq.arrival_time) * 1000.0
        ttft_histogram.labels(quantization="fp16").observe(ttft_ms)


def record_completion(seq: Sequence) -> None:
    """Updates Prometheus histograms: ttft_ms, tpot_ms, total_latency_ms,
    and increments completed_requests_total counter."""
    now = time.time()
    total_ms = (now - seq.arrival_time) * 1000.0

    # Total latency
    total_latency_histogram.labels(quantization="fp16").observe(total_ms)

    # TTFT (if not already recorded)
    if seq.first_token_time is not None:
        ttft_ms = (seq.first_token_time - seq.arrival_time) * 1000.0
        ttft_histogram.labels(quantization="fp16").observe(ttft_ms)

        # TPOT: (completion_time - first_token_time) / (tokens - 1)
        n_tokens = len(seq.generated_tokens)
        if n_tokens > 1:
            decode_time_ms = (now - seq.first_token_time) * 1000.0
            tpot_ms = decode_time_ms / (n_tokens - 1)
            tpot_histogram.labels(quantization="fp16").observe(tpot_ms)

    # Tokens generated
    tokens_generated_total.inc(len(seq.generated_tokens))

    # Request outcome
    if seq.state.value == "finished":
        requests_total.labels(status="completed").inc()
    elif seq.state.value == "failed":
        requests_total.labels(status="failed").inc()


def current_batch_size_gauge_set(n: int) -> None:
    """Updates the active batch size gauge."""
    active_batch_size_gauge.set(n)


def queue_depth_gauge_set(n: int) -> None:
    """Updates the queue depth gauge."""
    queue_depth_gauge.set(n)


def gpu_memory_gauge_set(mb: float) -> None:
    """Updates the GPU memory usage gauge."""
    gpu_memory_gauge.set(mb)


def kv_utilization_gauge_set(utilization: float) -> None:
    """Updates the KV-cache utilization gauge."""
    kv_cache_utilization_gauge.set(utilization)


def kv_pages_set(allocated: int, free: int) -> None:
    """Updates the physical KV block allocated/free gauges."""
    kv_pages_allocated_gauge.set(allocated)
    kv_pages_free_gauge.set(free)


def get_metrics_text() -> bytes:
    """Returns Prometheus exposition format text for /metrics endpoint."""
    return generate_latest(REGISTRY)
