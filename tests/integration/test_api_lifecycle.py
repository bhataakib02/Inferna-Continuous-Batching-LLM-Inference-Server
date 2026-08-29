"""Integration tests — full request lifecycle per docs/TESTING.md §3.

Tests use a mocked InferenceEngine (returns canned tokens) to verify:
API → Scheduler → Worker → eviction → metrics recording, end-to-end,
without requiring a GPU or real model weights.
"""

import asyncio
import json
import os
import time
import threading
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    """Set up environment variables for testing."""
    monkeypatch.setenv("API_KEY", "test-key-123")
    monkeypatch.setenv("AUTH_DISABLED", "false")
    monkeypatch.setenv("MODEL_PATH", "test-model")
    monkeypatch.setenv("MAX_OUTPUT_TOKENS", "2048")
    monkeypatch.setenv("MAX_PROMPT_TOKENS", "4096")
    monkeypatch.setenv("BLOCK_SIZE", "16")
    monkeypatch.setenv("TOTAL_KV_PAGES", "1024")
    monkeypatch.setenv("MAX_BATCH_SIZE", "32")
    monkeypatch.setenv("QUEUE_MAX_DEPTH", "256")


@pytest.fixture
def mock_engine():
    """Creates a mock InferenceEngine that returns canned responses."""
    engine = MagicMock()
    engine.is_loaded = True
    engine.tokenize.return_value = [1, 2, 3, 4, 5]  # 5 tokens
    engine.decode_tokens.return_value = "tok"
    engine.generate_complete.return_value = (
        "Paris",  # generated text
        5,         # prompt_token_count
        1,         # completion_token_count
        "eos",     # finish_reason
    )
    # For batched operations
    engine.prefill.return_value = None
    engine.decode_step.return_value = {}
    engine.tokenizer = MagicMock()
    engine.tokenizer.eos_token_id = 2
    return engine


@pytest.fixture
def client_direct(mock_engine):
    """Creates a test client using direct engine calls (no worker loop) for basic tests."""
    from src.api.app import app, set_engine, set_worker, reset_engine

    set_engine(mock_engine)
    # Set worker to None so non-streaming falls back correctly
    set_worker(None)
    with TestClient(app) as test_client:
        yield test_client
    reset_engine()


@pytest.fixture
def client_with_worker(mock_engine):
    """Creates a test client with a working scheduler + worker loop using mock engine."""
    from src.api.app import (
        app, set_engine, set_scheduler, set_worker, reset_engine,
    )
    from src.scheduler.scheduler import Scheduler
    from src.scheduler.policy import FIFOPolicy
    from src.kv_cache.manager import KVCacheManager
    from src.engine.worker import WorkerLoop, TokenEvent

    set_engine(mock_engine)

    # Set up real scheduler with small page pool
    kv_manager = KVCacheManager(total_pages=100, block_size=16)
    scheduler = Scheduler(kv_manager=kv_manager, policy=FIFOPolicy(), max_batch_size=8)
    set_scheduler(scheduler)

    # Create a custom worker that generates tokens synchronously via queue.put_nowait
    # rather than relying on an asyncio event loop (avoids event-loop threading issues in tests)
    worker = WorkerLoop(scheduler=scheduler, engine=mock_engine)

    def mock_step():
        """Custom step that processes sequences and emits tokens directly."""
        batch = scheduler.step()
        if not batch:
            time.sleep(0.001)
            return

        from src.scheduler.request import SequenceState

        to_prefill = [s for s in batch if s.state == SequenceState.PREFILLING]
        to_decode = [s for s in batch if s.state == SequenceState.DECODING]

        for seq in to_prefill:
            seq.mark_decoding()
            if seq.first_token_time is None:
                seq.first_token_time = time.time()

        for seq in to_decode:
            if seq.num_generated() < 3:
                token_id = 100 + seq.num_generated()
                seq.append_token(token_id)
                token_text = f"word{seq.num_generated()}"

                event = TokenEvent(
                    sequence_id=seq.id,
                    token_id=token_id,
                    token_text=token_text,
                )
                # Emit directly to the queue (bypassing event loop)
                queue = worker._token_queues.get(seq.id)
                if queue is not None:
                    queue.put_nowait(event)
            else:
                seq.mark_finished()
                event = TokenEvent(
                    sequence_id=seq.id,
                    finish_reason="length",
                )
                queue = worker._token_queues.get(seq.id)
                if queue is not None:
                    queue.put_nowait(event)

    worker._step = mock_step
    worker._running = True
    worker._thread = threading.Thread(target=_run_worker_loop, args=(worker,), daemon=True)
    worker._thread.start()
    set_worker(worker)

    with TestClient(app) as test_client:
        yield test_client

    worker._running = False
    # The app lifespan shutdown (on TestClient context exit) may already have
    # called _worker.stop(), which nulls worker._thread. Join defensively only if
    # the thread still exists. (Fixture-only concern; unrelated to Step 4A-pre.)
    thread = worker._thread
    if thread is not None:
        thread.join(timeout=2.0)
    reset_engine()


def _run_worker_loop(worker):
    """Run the worker loop in a thread."""
    while worker._running:
        try:
            worker._step()
        except Exception:
            time.sleep(0.01)


class TestHealthEndpoint:
    def test_health_returns_ok(self, client_direct):
        """GET /health returns status ok without auth."""
        response = client_direct.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "model_loaded" in data
        assert "uptime_s" in data

    def test_health_shows_model_loaded(self, client_direct):
        """GET /health reports model_loaded=True when engine is loaded."""
        response = client_direct.get("/health")
        data = response.json()
        assert data["model_loaded"] is True

    def test_health_no_auth_required(self, client_direct):
        """GET /health does not require an Authorization header."""
        response = client_direct.get("/health")
        assert response.status_code == 200


class TestAuthMiddleware:
    def test_rejects_missing_auth_header(self, client_direct):
        """Requests without an Authorization header are rejected with 422."""
        response = client_direct.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": False},
        )
        assert response.status_code == 422

    def test_rejects_invalid_bearer_format(self, client_direct):
        """Requests with malformed auth header get 401."""
        response = client_direct.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": False},
            headers={"Authorization": "InvalidFormat"},
        )
        assert response.status_code == 401

    def test_rejects_wrong_api_key(self, client_direct):
        """Requests with wrong API key are rejected with 401."""
        response = client_direct.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": False},
            headers={"Authorization": "Bearer wrong-key"},
        )
        assert response.status_code == 401

    def test_accepts_valid_api_key(self, client_with_worker):
        """Requests with correct API key pass auth."""
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": False},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 200

    def test_auth_disabled_bypasses_check(self, client_with_worker, monkeypatch):
        """When AUTH_DISABLED=true, any/no key is accepted."""
        monkeypatch.setenv("AUTH_DISABLED", "true")
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": False},
            headers={"Authorization": "Bearer anything"},
        )
        assert response.status_code == 200


class TestGenerateEndpoint:
    def test_successful_generation(self, client_with_worker):
        """Full request lifecycle: valid request returns GenerateResponse."""
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "The capital of France is", "max_tokens": 16, "stream": False},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "request_id" in data
        assert "text" in data
        assert data["finish_reason"] in ("eos", "length", "error")
        assert "prompt_tokens" in data
        assert "completion_tokens" in data
        assert "ttft_ms" in data
        assert "total_latency_ms" in data
        assert data["total_latency_ms"] >= 0

    def test_rejects_max_tokens_exceeding_limit(self, client_with_worker, monkeypatch):
        """max_tokens exceeding MAX_OUTPUT_TOKENS returns 400."""
        monkeypatch.setenv("MAX_OUTPUT_TOKENS", "100")
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 200, "stream": False},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 400
        assert "max_tokens" in response.json()["detail"].lower()

    def test_rejects_prompt_exceeding_token_limit(self, client_with_worker, mock_engine, monkeypatch):
        """Prompt exceeding MAX_PROMPT_TOKENS returns 400."""
        monkeypatch.setenv("MAX_PROMPT_TOKENS", "3")
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "a very long prompt", "max_tokens": 10, "stream": False},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 400
        assert "prompt length" in response.json()["detail"].lower()

    def test_invalid_temperature_rejected(self, client_direct):
        """Temperature outside [0.0, 2.0] is rejected by Pydantic validation."""
        response = client_direct.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "temperature": -1.0, "stream": False},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 422

    def test_invalid_top_p_rejected(self, client_direct):
        """top_p outside (0.0, 1.0] is rejected by Pydantic validation."""
        response = client_direct.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "top_p": 0.0, "stream": False},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 422

    def test_missing_prompt_rejected(self, client_direct):
        """Missing prompt field returns 422."""
        response = client_direct.post(
            "/generate",
            json={"max_tokens": 10, "stream": False},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 422


class TestStreamingEndpoint:
    def test_streaming_returns_sse_format(self, client_with_worker):
        """Streaming request returns text/event-stream content type."""
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": True},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

    def test_streaming_events_in_order(self, client_with_worker):
        """Verify SSE events arrive in order and terminate with [DONE]."""
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": True},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 200

        # Parse SSE events from response body
        events = []
        for line in response.text.strip().split("\n"):
            line = line.strip()
            if line.startswith("data: "):
                data = line[6:]
                events.append(data)

        # Should have token events followed by [DONE]
        # (worker emits 3 tokens then finishes)
        assert len(events) >= 1, f"Expected SSE events, got: {repr(response.text)}"
        assert events[-1] == "[DONE]"

        # Token events before [DONE] should have incrementing indices
        token_events = events[:-1]
        for i, evt_str in enumerate(token_events):
            evt = json.loads(evt_str)
            assert evt["index"] == i
            assert "token" in evt

    def test_streaming_has_request_id_header(self, client_with_worker):
        """Streaming response includes X-Request-ID header."""
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": True},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 200
        assert "x-request-id" in response.headers


class TestMetricsEndpoint:
    def test_metrics_returns_prometheus_format(self, client_with_worker):
        """GET /metrics returns text/plain Prometheus metrics."""
        response = client_with_worker.get(
            "/metrics",
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        assert "inferna_active_batch_size" in response.text

    def test_metrics_includes_scheduler_stats(self, client_with_worker):
        """Metrics include batch size and queue depth when scheduler is active."""
        response = client_with_worker.get(
            "/metrics",
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert "inferna_active_batch_size" in response.text
        assert "inferna_queue_depth" in response.text
        assert "inferna_kv_cache_utilization" in response.text


class TestBackpressure:
    def test_queue_depth_limit_returns_429(self, client_with_worker, monkeypatch):
        """When queue is at max depth, new requests get HTTP 429."""
        monkeypatch.setenv("QUEUE_MAX_DEPTH", "0")
        response = client_with_worker.post(
            "/generate",
            json={"prompt": "Hello", "max_tokens": 10, "stream": False},
            headers={"Authorization": "Bearer test-key-123"},
        )
        assert response.status_code == 429
        assert "capacity" in response.json()["detail"].lower()
