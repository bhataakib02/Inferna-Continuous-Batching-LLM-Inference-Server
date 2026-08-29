"""Phase 2 real-model integration test (Mandate §26).

Exercises a REAL tiny Transformers model + the REAL InferenceEngine + REAL
physical KV storage through prefill + decode over multiple sequences, and
proves that routing KV through the physical paged cache does NOT break
inference correctness: each sequence's batched greedy output equals its
isolated single-sequence greedy output.

This is NOT a performance test. Its sole purpose is correctness of the physical
KV path. Marked ``model`` so it can be excluded via ``pytest -m "not model"``.
"""

from __future__ import annotations

import os
import pytest

os.environ.setdefault("USE_TF", "0")

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.model

from src.engine.engine import InferenceEngine
from src.engine.sampling import sample_token
from src.scheduler.request import Sequence, SamplingParams

MODEL = os.environ.get("TEST_MODEL", "gpt2")
GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


@pytest.fixture(scope="module")
def engine():
    try:
        eng = InferenceEngine(MODEL, "fp16")
        eng._kv_num_blocks = 256
        eng._kv_block_size = 16
        eng.load()
    except Exception as e:
        pytest.skip(f"Could not load model {MODEL!r}: {e}")
    return eng


def _greedy_single(eng: InferenceEngine, prompt: str, n_tokens: int) -> list[int]:
    eng.clear_kv_caches()
    tokens = eng.tokenize(prompt)
    seq = Sequence(id="single", prompt_tokens=tokens, max_tokens=n_tokens, sampling_params=GREEDY)
    eng.paged_cache.allocate(seq.id, 0)
    logits = eng.prefill_logits([seq])
    first = sample_token(logits[seq.id], 0.0, 1.0)
    out = [first]
    seq.append_token(first)
    for _ in range(n_tokens - 1):
        res = eng.decode_step([seq])
        tok = res[seq.id]
        out.append(tok)
        seq.append_token(tok)
    eng.evict_kv_cache(seq.id)
    return out


def test_physical_kv_storage_is_real_and_configured(engine):
    """The engine built a real PagedKVCache whose dims come from the model config
    (not hard-coded), backed by real tensors on the model's device/dtype."""
    pc = engine.paged_cache
    assert pc is not None
    num_layers, n_kv_heads, head_dim = engine._model_dims()
    d = pc.describe()
    assert d["num_layers"] == num_layers
    assert d["num_heads"] == n_kv_heads
    assert d["head_dim"] == head_dim
    assert d["block_storage_shape"] == (pc.num_blocks, pc.block_size, n_kv_heads, head_dim)
    # Backing storage is a real tensor with a non-null data pointer.
    assert pc.storage_data_ptr(0, "k") != 0
    assert str(pc.device) == str(engine.device)


def test_prefill_writes_kv_into_physical_blocks(engine):
    """After prefill, each sequence's tokens actually live in its physical blocks:
    sequence_length matches the prompt length and the owned blocks back exactly
    that many token slots."""
    engine.clear_kv_caches()
    prompt = "The capital of France is"
    tokens = engine.tokenize(prompt)
    seq = Sequence(id="pf", prompt_tokens=tokens, max_tokens=4, sampling_params=GREEDY)
    engine.paged_cache.allocate(seq.id, 0)
    engine.prefill([seq])

    pc = engine.paged_cache
    assert pc.sequence_length(seq.id) == len(tokens)
    expected_blocks = (len(tokens) + pc.block_size - 1) // pc.block_size
    owned = pc.blocks_for_sequence(seq.id)
    assert len(owned) == expected_blocks
    # Ownership reverse-map agrees.
    for logical, blk in enumerate(owned):
        assert pc.owner_of(blk) == seq.id
        assert pc.logical_index_of(blk) == logical
    # Gathered KV context length equals the prompt length (no phantom tokens).
    k0 = pc.gather(seq.id)[0][0]  # (heads, seq, dim)
    assert k0.shape[1] == len(tokens)
    engine.evict_kv_cache(seq.id)


def test_batched_equals_isolated_via_physical_kv(engine):
    """Mandate §26 core: multi-sequence batched greedy generation, with all KV
    flowing through physical paged storage, equals isolated single-sequence
    greedy generation for every sequence."""
    prompts = [
        "Hello world",
        "The quick brown fox jumps over",
        "Artificial intelligence is",
    ]
    n_tokens = 8
    refs = {f"s{i}": _greedy_single(engine, p, n_tokens) for i, p in enumerate(prompts)}

    engine.clear_kv_caches()
    seqs = []
    for i, p in enumerate(prompts):
        s = Sequence(id=f"s{i}", prompt_tokens=engine.tokenize(p),
                     max_tokens=n_tokens, sampling_params=GREEDY)
        engine.paged_cache.allocate(s.id, 0)
        seqs.append(s)

    logits = engine.prefill_logits(seqs)
    out = {s.id: [] for s in seqs}
    for s in seqs:
        t = sample_token(logits[s.id], 0.0, 1.0)
        s.append_token(t)
        out[s.id].append(t)
    for _ in range(n_tokens - 1):
        res = engine.decode_step(seqs)
        for s in seqs:
            t = res[s.id]
            s.append_token(t)
            out[s.id].append(t)

    for i, p in enumerate(prompts):
        sid = f"s{i}"
        assert out[sid] == refs[sid], (
            f"Batched output via physical KV diverged from isolated greedy for {p!r}"
        )


def test_release_reuse_across_generations_preserves_correctness(engine):
    """Generate for A; free A; generate for a NEW sequence C that reuses A's
    freed physical blocks; C's output must equal its isolated greedy output —
    proving reuse of physical storage does not corrupt fresh generation."""
    engine.clear_kv_caches()
    ref_c = _greedy_single(engine, "In the beginning", 6)

    engine.clear_kv_caches()
    a = Sequence(id="A", prompt_tokens=engine.tokenize("Some earlier prompt here"),
                 max_tokens=6, sampling_params=GREEDY)
    engine.paged_cache.allocate(a.id, 0)
    logits = engine.prefill_logits([a])
    a.append_token(sample_token(logits[a.id], 0.0, 1.0))
    for _ in range(4):
        a.append_token(engine.decode_step([a])[a.id])
    a_blocks = set(engine.paged_cache.blocks_for_sequence(a.id))
    engine.evict_kv_cache(a.id)

    # New sequence C reuses freed storage.
    c = Sequence(id="C", prompt_tokens=engine.tokenize("In the beginning"),
                 max_tokens=6, sampling_params=GREEDY)
    engine.paged_cache.allocate(c.id, 0)
    logits = engine.prefill_logits([c])
    out_c = [sample_token(logits[c.id], 0.0, 1.0)]
    c.append_token(out_c[0])
    for _ in range(5):
        t = engine.decode_step([c])[c.id]
        out_c.append(t)
        c.append_token(t)

    c_blocks = set(engine.paged_cache.blocks_for_sequence(c.id))
    assert c_blocks & a_blocks, "C did not reuse any of A's freed physical blocks"
    assert out_c == ref_c, "Generation after physical-block reuse diverged from isolated greedy"
    engine.evict_kv_cache(c.id)
