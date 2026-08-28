"""Tests for honest LoRA adapter behaviour and real KV-cache metrics.

These verify that:
  * the adapter endpoint does NOT fake success — without PEFT it returns 501,
    and the engine's load_adapter raises rather than pretending;
  * KV-cache metrics reflect the REAL physical paged cache state.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("USE_TF", "0")

torch = pytest.importorskip("torch")

from src.engine.engine import InferenceEngine  # noqa: E402
from src.metrics import exporter  # noqa: E402


def test_load_adapter_raises_without_peft(monkeypatch):
    """Engine.load_adapter must raise (not fake success) when PEFT is absent."""
    eng = InferenceEngine.__new__(InferenceEngine)  # no model load needed
    monkeypatch.setattr(InferenceEngine, "peft_available", staticmethod(lambda: False))
    with pytest.raises(RuntimeError, match="peft"):
        eng.load_adapter("some-adapter", "/nonexistent/path")


def test_active_adapter_defaults_none():
    eng = InferenceEngine.__new__(InferenceEngine)
    assert eng.active_adapter is None


def test_kv_pages_gauges_reflect_real_paged_cache():
    """kv_pages_set + utilization gauge should reflect actual allocated blocks."""
    from src.kv_cache.paged_cache import PagedKVCache

    cache = PagedKVCache(num_layers=1, num_blocks=10, block_size=4,
                         num_heads=2, head_dim=3)
    cache.allocate("s1", 4)
    allocated = cache.num_blocks - cache.num_free_blocks()
    exporter.kv_pages_set(allocated, cache.num_free_blocks())
    exporter.kv_utilization_gauge_set(cache.utilization())

    text = exporter.get_metrics_text().decode()
    assert "inferna_kv_pages_allocated 4.0" in text
    assert "inferna_kv_pages_free 6.0" in text
    assert "inferna_kv_cache_utilization 0.4" in text


def test_gpu_memory_gauge_zero_without_cuda():
    """On CPU we never fabricate GPU memory; gauge stays at its default 0."""
    if torch.cuda.is_available():  # pragma: no cover
        pytest.skip("CUDA present; this asserts CPU behaviour")
    text = exporter.get_metrics_text().decode()
    # The gauge exists but is 0 (never set to a fake value on CPU).
    assert "inferna_gpu_memory_used_mb 0.0" in text
