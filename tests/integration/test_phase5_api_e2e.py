"""Phase 5 §12 — API end-to-end test suite (REAL tiny CPU model, REAL API layer).

Drives the ACTUAL FastAPI application (src/api/app.py) with a REAL
``InferenceEngine`` loaded on the tiny CPU model, wired exactly like production
(real Scheduler over the engine's physical PagedKVCache + real WorkerLoop
background thread). NOTHING is mocked and NO response text is hard-coded — the
generated text is produced by the real model through the real continuous-batching
runtime.

Verified path (§12):
    HTTP request -> API validation -> request creation -> scheduler -> real model
    -> generation -> HTTP response

Covered: health, deterministic generation (equals independent HF greedy),
invalid request (validation + limits), multiple requests, and concurrent
requests (the API supports concurrency via the background worker).

Marked ``model``. Skips cleanly if the tiny model is unavailable (§13).
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("fastapi")

pytestmark = pytest.mark.model

from fastapi.testclient import TestClient

from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import SamplingParams, Sequence
from src.scheduler.scheduler import Scheduler
from tests.fixtures.tiny_model import EngineUnavailable, load_tiny_engine

AUTH = {"Authorization": "Bearer phase5-key"}
GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


@pytest.fixture(scope="module")
def real_api_client():
    """Real API app wired to a real tiny-model engine + real worker thread."""
    monkey = pytest.MonkeyPatch()
    monkey.setenv("API_KEY", "phase5-key")
    monkey.setenv("AUTH_DISABLED", "false")
    monkey.setenv("MODEL_PATH", "gpt2")
    monkey.setenv("MAX_OUTPUT_TOKENS", "256")
    monkey.setenv("MAX_PROMPT_TOKENS", "4096")

    try:
        engine = load_tiny_engine(kv_num_blocks=256, kv_block_size=16)
    except EngineUnavailable as e:
        monkey.undo()
        pytest.skip(str(e))

    from src.api import app as app_module

    # Real scheduler over the engine's physical cache (single source of truth).
    scheduler = Scheduler(
        capacity=engine.paged_cache,
        policy=FIFOPolicy(),
        max_batch_size=8,
        on_evict=engine.evict_kv_cache,
    )
    app_module.set_engine(engine)
    app_module.set_scheduler(scheduler)
    app_module.set_worker(None)  # let get_worker() build+start it on the app loop

    with TestClient(app_module.app) as client:
        yield client, engine

    app_module.reset_engine()
    monkey.undo()


def _hf_greedy(engine, prompt: str, n_tokens: int) -> str:
    toks = engine.tokenize(prompt)
    ids = torch.tensor([toks])
    attn = torch.ones(1, len(toks), dtype=torch.long)
    with torch.no_grad():
        gen = engine.model.generate(
            ids, attention_mask=attn, max_new_tokens=n_tokens, do_sample=False,
            pad_token_id=engine.tokenizer.eos_token_id,
        )
    out_ids = gen[0, len(toks):].tolist()
    return engine.decode_tokens(out_ids)


# ── health ───────────────────────────────────────────────────────────────────

def test_health_reports_real_model_loaded(real_api_client):
    client, _ = real_api_client
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True  # real engine really loaded


# ── deterministic generation equals independent HF greedy ────────────────────

def test_generate_deterministic_matches_reference(real_api_client):
    client, engine = real_api_client
    prompt, n = "The capital of France is", 8
    expected = _hf_greedy(engine, prompt, n)

    r = client.post(
        "/generate",
        json={"prompt": prompt, "max_tokens": n, "temperature": 0.0, "top_p": 1.0,
              "stream": False},
        headers=AUTH,
    )
    assert r.status_code == 200
    data = r.json()
    assert data["prompt_tokens"] == len(engine.tokenize(prompt))
    assert data["completion_tokens"] >= 1
    # Text came from the REAL model and equals independent HF greedy.
    assert data["text"] == expected, f"API text {data['text']!r} != HF {expected!r}"
    assert data["finish_reason"] in ("length", "eos")


# ── invalid request ──────────────────────────────────────────────────────────

def test_invalid_missing_prompt(real_api_client):
    client, _ = real_api_client
    r = client.post("/generate", json={"max_tokens": 8, "stream": False}, headers=AUTH)
    assert r.status_code == 422


def test_invalid_max_tokens_exceeds_limit(real_api_client):
    client, _ = real_api_client
    r = client.post(
        "/generate",
        json={"prompt": "Hello", "max_tokens": 999999, "stream": False},
        headers=AUTH,
    )
    assert r.status_code == 400
    assert "max_tokens" in r.json()["detail"].lower()


def test_invalid_wrong_api_key(real_api_client):
    client, _ = real_api_client
    r = client.post(
        "/generate",
        json={"prompt": "Hello", "max_tokens": 4, "stream": False},
        headers={"Authorization": "Bearer wrong"},
    )
    assert r.status_code == 401


# ── multiple requests (sequential) ───────────────────────────────────────────

def test_multiple_requests_each_correct(real_api_client):
    client, engine = real_api_client
    cases = [
        ("The capital of France is", 6),
        ("Once upon a time in a land", 6),
        ("Machine learning models can", 6),
    ]
    for prompt, n in cases:
        expected = _hf_greedy(engine, prompt, n)
        r = client.post(
            "/generate",
            json={"prompt": prompt, "max_tokens": n, "temperature": 0.0, "top_p": 1.0,
                  "stream": False},
            headers=AUTH,
        )
        assert r.status_code == 200
        assert r.json()["text"] == expected


# ── concurrent requests (the API supports concurrency via the worker) ────────

def test_concurrent_requests_each_correct(real_api_client):
    import concurrent.futures as cf

    client, engine = real_api_client
    cases = [
        ("The capital of France is", 6),
        ("Once upon a time in a land", 6),
        ("Neural networks learn from data", 6),
        ("A story about a brave knight", 6),
    ]
    expected = {p: _hf_greedy(engine, p, n) for p, n in cases}

    def _call(case):
        prompt, n = case
        r = client.post(
            "/generate",
            json={"prompt": prompt, "max_tokens": n, "temperature": 0.0, "top_p": 1.0,
                  "stream": False},
            headers=AUTH,
        )
        return prompt, r

    with cf.ThreadPoolExecutor(max_workers=len(cases)) as ex:
        results = list(ex.map(_call, cases))

    for prompt, r in results:
        assert r.status_code == 200, f"{prompt}: {r.status_code} {r.text}"
        assert r.json()["text"] == expected[prompt], \
            f"concurrent generation for {prompt!r} != HF greedy reference"

    # Clean KV after the concurrent burst drains.
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks
