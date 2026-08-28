"""Batched inference correctness tests (CPU, real tiny model).

These tests load the real ``gpt2`` model (small, CPU-friendly, cached locally in
CI via HF hub) and verify that TRUE batched execution is numerically equivalent
to single-sequence execution under deterministic greedy decoding, and that
per-sequence state (KV, sampling, stopping) never bleeds across the batch.

Marked ``model`` so they can be deselected on machines without the model:
    pytest -m "not model"
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("USE_TF", "0")

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

# These tests load a real (tiny) HF model. Mark the whole module so the suite
# is honestly partitionable:  `pytest -m "not model"` skips them.
pytestmark = pytest.mark.model

from src.engine.engine import InferenceEngine  # noqa: E402
from src.engine.sampling import sample_token  # noqa: E402
from src.scheduler.request import Sequence, SamplingParams  # noqa: E402

MODEL = os.environ.get("TEST_MODEL", "gpt2")
GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


@pytest.fixture(scope="module")
def engine():
    try:
        eng = InferenceEngine(MODEL, "fp16")
        eng._kv_num_blocks = 512
        eng._kv_block_size = 16
        eng.load()
    except Exception as e:  # pragma: no cover - environment/network dependent
        pytest.skip(f"Could not load model {MODEL!r}: {e}")
    return eng


def _greedy_single(eng, prompt: str, n: int) -> list[int]:
    ids = eng.tokenize(prompt)
    seq = Sequence(id="single", prompt_tokens=ids, max_tokens=n, sampling_params=GREEDY)
    eng.clear_kv_caches()
    eng.paged_cache.allocate("single", 0)
    logs = eng.prefill_logits([seq])
    out = [sample_token(logs["single"], 0.0, 1.0)]
    seq.append_token(out[0])
    for _ in range(n - 1):
        r = eng.decode_step([seq])
        out.append(r["single"])
        seq.append_token(r["single"])
    eng.evict_kv_cache("single")
    return out


def _greedy_batched(eng, prompts: list[str], n: int) -> dict[str, list[int]]:
    eng.clear_kv_caches()
    seqs = []
    for i, p in enumerate(prompts):
        s = Sequence(id=f"s{i}", prompt_tokens=eng.tokenize(p), max_tokens=n, sampling_params=GREEDY)
        eng.paged_cache.allocate(s.id, 0)
        seqs.append(s)
    logs = eng.prefill_logits(seqs)
    out: dict[str, list[int]] = {s.id: [] for s in seqs}
    for s in seqs:
        t = sample_token(logs[s.id], 0.0, 1.0)
        s.append_token(t)
        out[s.id].append(t)
    for _ in range(n - 1):
        r = eng.decode_step(seqs)
        for s in seqs:
            s.append_token(r[s.id])
            out[s.id].append(r[s.id])
    return out


def test_single_request_generates_coherent_output(engine):
    out = _greedy_single(engine, "The capital of France is", 10)
    assert len(out) == 10
    text = engine.decode_tokens(out)
    assert isinstance(text, str) and len(text) > 0


def test_two_requests_batched_equal_single(engine):
    prompts = ["The capital of France is", "Once upon a time"]
    ref = {f"s{i}": _greedy_single(engine, p, 12) for i, p in enumerate(prompts)}
    bat = _greedy_batched(engine, prompts, 12)
    for i in range(len(prompts)):
        assert bat[f"s{i}"] == ref[f"s{i}"], f"batched != single for prompt {i}"


def test_many_variable_length_prompts_batched_equal_single(engine):
    prompts = [
        "Hello",
        "The capital of France is",
        "Machine learning is a field that studies",
        "In the beginning",
    ]
    ref = {f"s{i}": _greedy_single(engine, p, 8) for i, p in enumerate(prompts)}
    bat = _greedy_batched(engine, prompts, 8)
    for i in range(len(prompts)):
        assert bat[f"s{i}"] == ref[f"s{i}"], f"variable-length mismatch at {i}"


def test_batched_forward_is_single_pass(engine, monkeypatch):
    """Assert decode_step issues exactly ONE model forward call for N sequences
    (i.e. genuinely batched, not a per-sequence loop)."""
    engine.clear_kv_caches()
    seqs = []
    for i, p in enumerate(["Hello there", "The sky is"]):
        s = Sequence(id=f"c{i}", prompt_tokens=engine.tokenize(p), max_tokens=4, sampling_params=GREEDY)
        engine.paged_cache.allocate(s.id, 0)
        seqs.append(s)
    engine.prefill(seqs)  # marks nothing; just fills KV

    calls = {"n": 0}
    real_model = engine.model

    class CountingModel:
        def __call__(self, *a, **k):
            calls["n"] += 1
            return real_model(*a, **k)

        def __getattr__(self, name):
            return getattr(real_model, name)

    monkeypatch.setattr(engine, "model", CountingModel())
    engine.decode_step(seqs)
    assert calls["n"] == 1, f"expected 1 batched forward, got {calls['n']}"


def test_per_sequence_sampling_isolation(engine):
    """A greedy sequence and a high-temperature sequence share one batch; the
    greedy one must still match its single-sequence greedy output (sampling
    params do not bleed across sequences)."""
    engine.clear_kv_caches()
    greedy_ref = _greedy_single(engine, "The capital of France is", 8)

    engine.clear_kv_caches()
    s_greedy = Sequence(id="g", prompt_tokens=engine.tokenize("The capital of France is"),
                        max_tokens=8, sampling_params=GREEDY)
    s_hot = Sequence(id="h", prompt_tokens=engine.tokenize("Once upon a time"),
                     max_tokens=8, sampling_params=SamplingParams(temperature=1.5, top_p=0.9))
    for s in (s_greedy, s_hot):
        engine.paged_cache.allocate(s.id, 0)
    logs = engine.prefill_logits([s_greedy, s_hot])
    got = [sample_token(logs["g"], 0.0, 1.0)]
    s_greedy.append_token(got[0])
    s_hot.append_token(sample_token(logs["h"], 1.5, 0.9))
    for _ in range(7):
        r = engine.decode_step([s_greedy, s_hot])
        got.append(r["g"])
        s_greedy.append_token(r["g"])
        s_hot.append_token(r["h"])
    assert got == greedy_ref, "greedy output changed when batched with a sampled seq"


def test_early_finish_does_not_corrupt_survivors(engine):
    """When one sequence leaves the batch early, the remaining sequences keep
    producing the same tokens they would have alone."""
    prompts = ["The capital of France is", "Once upon a time"]
    ref = {f"s{i}": _greedy_single(engine, p, 10) for i, p in enumerate(prompts)}

    engine.clear_kv_caches()
    seqs = []
    for i, p in enumerate(prompts):
        s = Sequence(id=f"s{i}", prompt_tokens=engine.tokenize(p), max_tokens=10, sampling_params=GREEDY)
        engine.paged_cache.allocate(s.id, 0)
        seqs.append(s)
    logs = engine.prefill_logits(seqs)
    got = {s.id: [] for s in seqs}
    for s in seqs:
        t = sample_token(logs[s.id], 0.0, 1.0)
        s.append_token(t)
        got[s.id].append(t)

    active = list(seqs)
    for step in range(9):
        r = engine.decode_step(active)
        for s in active:
            s.append_token(r[s.id])
            got[s.id].append(r[s.id])
        # Drop s0 after 4 decode steps to simulate early completion.
        if step == 3:
            engine.evict_kv_cache("s0")
            active = [s for s in active if s.id != "s0"]

    # s1 (the survivor) must match its single-sequence reference fully.
    assert got["s1"] == ref["s1"], "survivor tokens diverged after peer finished"
