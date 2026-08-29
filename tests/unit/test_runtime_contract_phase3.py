"""Phase 3 Step 2 — unit tests for the typed runtime contract (no model).

These verify the contract is a NON-DUPLICATING view over the authoritative
objects (``Sequence``, ``PagedKVCache``), that KV state stays owned by the
physical cache, and that per-sequence position/stopping/sampling facts are
read-through (not copied).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.engine.runtime_contract import (
    BatchInput,
    BatchOutput,
    KVStateRef,
    KVStore,
    ModelMetadata,
    RuntimeContract,
    SequenceView,
    make_sequence_views,
)
from src.kv_cache.paged_cache import PagedKVCache
from src.scheduler.request import SamplingParams, Sequence, SequenceState


def make_cache(num_blocks=8, block_size=4, num_layers=2, num_heads=3, head_dim=5):
    return PagedKVCache(num_layers, num_blocks, block_size, num_heads, head_dim,
                        dtype=torch.float32, device="cpu")


def new_kv(cache, n):
    return [(torch.randn(n, cache.num_heads, cache.head_dim),
             torch.randn(n, cache.num_heads, cache.head_dim)) for _ in range(cache.num_layers)]


def make_seq(sid="A", prompt=(1, 2, 3), max_tokens=5, temp=0.0, top_p=1.0):
    return Sequence(id=sid, prompt_tokens=list(prompt), max_tokens=max_tokens,
                    sampling_params=SamplingParams(temperature=temp, top_p=top_p))


# ── SequenceView is a live reference, not a copy (no duplicate state) ─────────

def test_view_reflects_live_sequence_mutation():
    s = make_seq()
    v = SequenceView(seq=s)
    assert v.next_position == 3
    assert v.last_token_id == 3
    s.append_token(99)  # mutate the authoritative object
    # The view immediately reflects it — proves it holds a reference, not a copy.
    assert v.next_position == 4
    assert v.last_token_id == 99
    assert v.generated_tokens is s.generated_tokens  # same list object


def test_view_state_and_stopping_are_read_through():
    s = make_seq(max_tokens=2)
    v = SequenceView(seq=s)
    assert v.state == SequenceState.PENDING
    assert v.is_finished is False
    assert v.reached_max_tokens is False
    s.append_token(10)
    s.append_token(11)
    assert v.reached_max_tokens is True
    s.mark_finished()
    assert v.state == SequenceState.FINISHED
    assert v.is_finished is True


def test_view_sampling_params_are_per_sequence():
    a = make_seq("A", temp=0.0, top_p=1.0)
    b = make_seq("B", temp=0.7, top_p=0.9)
    va, vb = SequenceView(seq=a), SequenceView(seq=b)
    assert va.sampling_params.temperature == 0.0
    assert vb.sampling_params.temperature == 0.7
    assert va.sampling_params is a.sampling_params  # reference, not copy


# ── KV state stays owned by PagedKVCache; KVStateRef is a pointer ─────────────

def test_kv_state_ref_holds_no_tensors():
    c = make_cache()
    c.allocate("A", 0)
    c.append("A", new_kv(c, 6))  # 6 tokens -> 2 blocks
    ref = KVStateRef.from_cache(c, "A")
    assert ref.sequence_id == "A"
    assert ref.context_length == 6
    assert len(ref.physical_blocks) == 2
    # It exposes only ids + length, never tensors.
    assert not hasattr(ref, "k")
    assert not hasattr(ref, "v")
    # The authoritative store still holds the real tensors.
    gathered = c.gather("A")
    assert gathered[0][0].shape[1] == 6


def test_view_context_length_prefers_physical_cache():
    c = make_cache()
    s = make_seq("A", prompt=(1, 2, 3, 4))
    c.allocate("A", 0)
    c.append("A", new_kv(c, 4))
    v = make_sequence_views([s], c)[0]
    assert v.kv is not None
    assert v.context_length == 4  # from the physical cache
    assert v.physical_blocks == tuple(c.blocks_for_sequence("A"))


def test_view_without_cache_falls_back_to_sequence_counts():
    s = make_seq("A", prompt=(1, 2, 3))
    s.append_token(7)
    v = SequenceView(seq=s)  # no cache
    assert v.kv is None
    assert v.context_length == 4  # 3 prompt + 1 generated
    assert v.physical_blocks == ()


# ── BatchInput / BatchOutput are derived, order-preserving descriptors ────────

def test_batch_input_derived_from_real_state():
    c = make_cache()
    seqs = []
    for sid, n in [("A", 4), ("B", 6), ("C", 2)]:
        s = make_seq(sid, prompt=tuple(range(1, n + 1)))
        c.allocate(sid, 0)
        c.append(sid, new_kv(c, n))
        seqs.append(s)
    bi = BatchInput.from_sequences(seqs, c)
    assert bi.sequence_ids == ["A", "B", "C"]
    assert bi.batch_size == 3
    assert bi.context_lengths == [4, 6, 2]
    assert bi.position_ids == [4, 6, 2]  # next absolute position == context length


def test_batch_output_roundtrip_and_order():
    result = {"B": 20, "A": 10, "C": 30}
    bo = BatchOutput.from_dict(["A", "B", "C"], result)
    assert bo.sequence_ids == ("A", "B", "C")
    assert bo.sampled_token_ids == (10, 20, 30)  # reordered to match ids
    assert bo.as_dict() == {"A": 10, "B": 20, "C": 30}


# ── Protocols document the existing surfaces (structural, no rewrite) ─────────

def test_paged_kv_cache_satisfies_kvstore_protocol():
    c = make_cache()
    assert isinstance(c, KVStore)


def test_model_metadata_is_frozen_value_object():
    md = ModelMetadata(num_layers=2, num_kv_heads=3, head_dim=5, dtype="torch.float32",
                        device="cpu", block_size=4, num_blocks=8)
    with pytest.raises(Exception):
        md.num_layers = 99  # frozen dataclass


# ── No duplicate state: exactly one place each fact lives ─────────────────────

def test_no_duplicate_sequence_state():
    """The view exposes token/position/stopping/sampling by reference to the one
    Sequence; there is no second mutable copy that could drift."""
    s = make_seq("A", prompt=(1, 2, 3))
    v = SequenceView(seq=s)
    assert v.seq is s
    assert v.prompt_tokens is s.prompt_tokens
    assert v.generated_tokens is s.generated_tokens
    assert v.sampling_params is s.sampling_params
