"""Phase 3 Step 2 — model-marked tests: the real engine satisfies the runtime
contract, and single + batched execution still work when described through the
contract types. Marked ``model``; deselect with ``pytest -m "not model"``.

These are compatibility/regression tests: they assert the contract is an honest
description of the EXISTING engine, not a replacement. They do not change the
engine's behavior.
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
from src.engine.runtime import ModelRuntime
from src.engine.runtime_contract import (
    BatchInput,
    BatchOutput,
    KVStore,
    ModelMetadata,
    RuntimeContract,
    make_sequence_views,
)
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


def test_engine_satisfies_existing_and_new_protocols(engine):
    """Backward compat: the engine is still a ModelRuntime AND satisfies the new
    RuntimeContract / its paged_cache satisfies KVStore — no rewrite needed."""
    assert isinstance(engine, ModelRuntime)          # existing Phase 1A protocol
    assert isinstance(engine, RuntimeContract)        # new Step 2 superset
    assert isinstance(engine.paged_cache, KVStore)    # physical cache surface


def test_model_metadata_from_engine_matches_cache(engine):
    md = ModelMetadata.from_engine(engine)
    pc = engine.paged_cache
    assert md.num_layers == pc.num_layers
    assert md.num_kv_heads == pc.num_heads
    assert md.head_dim == pc.head_dim
    assert md.block_size == pc.block_size
    assert md.num_blocks == pc.num_blocks
    assert md.device == str(pc.device)
    # GQA-awareness: kv heads may be <= attention heads, never assume equal.
    if md.num_attention_heads is not None:
        assert md.num_kv_heads <= md.num_attention_heads


def _greedy_single(engine, prompt, n):
    engine.clear_kv_caches()
    s = Sequence(id="single", prompt_tokens=engine.tokenize(prompt), max_tokens=n,
                 sampling_params=GREEDY)
    engine.paged_cache.allocate(s.id, 0)
    logits = engine.prefill_logits([s])
    out = [sample_token(logits[s.id], 0.0, 1.0)]
    s.append_token(out[0])
    for _ in range(n - 1):
        t = engine.decode_step([s])[s.id]
        out.append(t)
        s.append_token(t)
    engine.evict_kv_cache(s.id)
    return out


def test_single_sequence_execution_still_works(engine):
    """Requirement 1: single-sequence execution unchanged, describable via views."""
    engine.clear_kv_caches()
    s = Sequence(id="A", prompt_tokens=engine.tokenize("The capital of France is"),
                 max_tokens=6, sampling_params=GREEDY)
    engine.paged_cache.allocate(s.id, 0)
    logits = engine.prefill_logits([s])
    t0 = sample_token(logits[s.id], 0.0, 1.0)
    s.append_token(t0)

    # Describe the batch via the contract; positions must be per-sequence.
    bi = BatchInput.from_sequences([s], engine.paged_cache)
    assert bi.batch_size == 1
    assert bi.context_lengths == [engine.paged_cache.sequence_length("A")]
    assert bi.position_ids == [engine.paged_cache.sequence_length("A")]

    res = engine.decode_step([s])
    bo = BatchOutput.from_dict(["A"], res)
    assert bo.as_dict()["A"] == res["A"]
    engine.evict_kv_cache(s.id)


def test_batched_execution_still_equals_isolated_via_contract(engine):
    """Requirements 2,5,6,7: batched execution matches isolated greedy; the
    contract's per-sequence position/sampling/stopping views are consistent."""
    prompts = ["Hello world", "The quick brown fox", "Machine learning is"]
    n = 6
    refs = {f"s{i}": _greedy_single(engine, p, n) for i, p in enumerate(prompts)}

    engine.clear_kv_caches()
    seqs = []
    for i, p in enumerate(prompts):
        s = Sequence(id=f"s{i}", prompt_tokens=engine.tokenize(p), max_tokens=n,
                     sampling_params=GREEDY)
        engine.paged_cache.allocate(s.id, 0)
        seqs.append(s)

    logits = engine.prefill_logits(seqs)
    out = {s.id: [] for s in seqs}
    for s in seqs:
        t = sample_token(logits[s.id], 0.0, 1.0)
        s.append_token(t)
        out[s.id].append(t)

    for _ in range(n - 1):
        # Per-sequence position/sampling views before the step.
        views = make_sequence_views(seqs, engine.paged_cache)
        assert [v.sampling_params.temperature for v in views] == [0.0, 0.0, 0.0]
        assert [v.next_position for v in views] == [
            engine.paged_cache.sequence_length(s.id) for s in seqs
        ]
        res = engine.decode_step(seqs)
        for s in seqs:
            t = res[s.id]
            s.append_token(t)
            out[s.id].append(t)

    for i, p in enumerate(prompts):
        assert out[f"s{i}"] == refs[f"s{i}"], f"batched != isolated for {p!r}"


def test_kv_state_remains_owned_by_paged_cache(engine):
    """Requirement 4: after execution, KV lives in PagedKVCache; the view only
    references it (no tensors held on the view side)."""
    engine.clear_kv_caches()
    s = Sequence(id="A", prompt_tokens=engine.tokenize("In the beginning"),
                 max_tokens=4, sampling_params=GREEDY)
    engine.paged_cache.allocate(s.id, 0)
    engine.prefill([s])
    view = make_sequence_views([s], engine.paged_cache)[0]
    assert view.kv is not None
    assert view.physical_blocks == tuple(engine.paged_cache.blocks_for_sequence("A"))
    assert not hasattr(view.kv, "k") and not hasattr(view.kv, "v")
    # Real KV is retrievable only from the authoritative store.
    assert engine.paged_cache.gather("A")[0][0].shape[1] == engine.paged_cache.sequence_length("A")
    engine.evict_kv_cache(s.id)
