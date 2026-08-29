"""Phase 5 §6 — Batch-correctness test suite (REAL tiny CPU model + REAL worker).

Drives the ACTUAL production control flow (Scheduler.submit -> WorkerLoop.step_once
-> Scheduler.step admit/evict -> InferenceEngine.prefill_logits/decode_step ->
PagedKVCache physical KV -> per-sequence sample_token) and asserts on ACTUAL
generated token sequences — never request counts or metadata alone.

Correctness reference is an INDEPENDENT Hugging Face ``model.generate`` greedy
result. The equivalence proven:

    batched(A) == individual(A)   and   batched(B) == individual(B)

covers §6: 1 / 2 / N requests, different prompt lengths, different output
lengths, completion-while-others-continue, deterministic greedy, and
batched-vs-individual equivalence.

Marked ``model``. Skips cleanly if the tiny model is unavailable (§13).
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.model

from src.engine.worker import WorkerLoop
from src.kv_cache.manager import KVCacheManager
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SamplingParams
from src.scheduler.scheduler import Scheduler

GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


# ── helpers (real worker, real references) ────────────────────────────────────

def _make_worker(engine):
    """Real Scheduler + WorkerLoop wired exactly like production (app.get_worker):
    the scheduler's capacity view IS the engine's physical PagedKVCache (single
    source of truth), and on_evict releases physical blocks."""
    sched = Scheduler(
        capacity=engine.paged_cache,
        policy=FIFOPolicy(),
        max_batch_size=8,
        on_evict=engine.evict_kv_cache,
    )
    return WorkerLoop(scheduler=sched, engine=engine), sched


def _seq(engine, sid, prompt, max_tokens, sampling=GREEDY):
    return Sequence(id=sid, prompt_tokens=engine.tokenize(prompt),
                    max_tokens=max_tokens, sampling_params=sampling, arrival_time=0.0)


def _hf_greedy(engine, prompt, n_tokens):
    toks = engine.tokenize(prompt)
    ids = torch.tensor([toks])
    attn = torch.ones(1, len(toks), dtype=torch.long)
    with torch.no_grad():
        gen = engine.model.generate(
            ids, attention_mask=attn, max_new_tokens=n_tokens, do_sample=False,
            pad_token_id=engine.tokenizer.eos_token_id,
        )
    return gen[0, len(toks):].tolist()


def _run_to_completion(worker, sched, max_steps=300):
    for _ in range(max_steps):
        evt = worker.step_once()
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break


def _run_single_via_worker(engine, prompt, n):
    """Run ONE request alone through the real worker; return generated tokens."""
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    s = _seq(engine, "solo", prompt, n)
    sched.submit(s)
    _run_to_completion(worker, sched)
    return list(s.generated_tokens)


# ── §6.1 one request ─────────────────────────────────────────────────────────

def test_single_request_matches_reference(tiny_engine):
    prompt, n = "The capital of France is", 8
    ref = _hf_greedy(tiny_engine, prompt, n)
    out = _run_single_via_worker(tiny_engine, prompt, n)
    assert out == ref
    assert tiny_engine.paged_cache.num_free_blocks() == tiny_engine.paged_cache.num_blocks


# ── §6.2 two requests + §6.8 batched == individual ───────────────────────────

def test_two_requests_batched_equals_individual(tiny_engine):
    a = ("The capital of France is", 8)
    b = ("Once upon a time in a land", 8)

    ind_a = _run_single_via_worker(tiny_engine, *a)
    ind_b = _run_single_via_worker(tiny_engine, *b)

    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)
    sa = _seq(tiny_engine, "A", *a)
    sb = _seq(tiny_engine, "B", *b)
    sched.submit(sa)
    sched.submit(sb)
    _run_to_completion(worker, sched)

    assert sa.generated_tokens == ind_a, "batched(A) != individual(A)"
    assert sb.generated_tokens == ind_b, "batched(B) != individual(B)"
    assert tiny_engine.paged_cache.num_free_blocks() == tiny_engine.paged_cache.num_blocks


# ── §6.3/§6.4 N requests, different prompt lengths ───────────────────────────

def test_n_requests_different_prompt_lengths_equivalence(tiny_engine):
    specs = {
        "A": ("Hello", 6),                                   # very short prompt
        "B": ("The capital of France is Paris and", 6),      # medium prompt
        "C": ("Artificial intelligence and machine learning systems", 6),  # longer
    }
    refs = {sid: _hf_greedy(tiny_engine, p, n) for sid, (p, n) in specs.items()}

    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)
    seqs = {sid: _seq(tiny_engine, sid, p, n) for sid, (p, n) in specs.items()}
    for s in seqs.values():
        sched.submit(s)
    _run_to_completion(worker, sched)

    for sid in specs:
        assert seqs[sid].generated_tokens == refs[sid], f"{sid} batched != reference"
    assert tiny_engine.paged_cache.num_free_blocks() == tiny_engine.paged_cache.num_blocks


# ── §6.5/§6.6 different OUTPUT lengths + completion while others continue ─────

def test_different_output_lengths_completion_while_others_continue(tiny_engine):
    specs = {
        "A": ("The capital of France is", 3),        # finishes earliest
        "B": ("Once upon a time in a land far", 10), # keeps decoding
        "C": ("Machine learning models can", 7),
    }
    refs = {sid: _hf_greedy(tiny_engine, p, n) for sid, (p, n) in specs.items()}

    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)
    seqs = {sid: _seq(tiny_engine, sid, p, n) for sid, (p, n) in specs.items()}
    for s in seqs.values():
        sched.submit(s)

    # Capture real membership from the runtime StepEvent log.
    membership: list[frozenset] = []
    for _ in range(300):
        evt = worker.step_once()
        if evt is not None:
            membership.append(frozenset(evt.active_ids))
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    # A (shortest) leaves while B still runs -> a real step with B and not A.
    assert any("B" in m and "A" not in m for m in membership), \
        "expected B to keep decoding after A completed"
    # All outputs correct despite differing completion times.
    for sid in specs:
        assert seqs[sid].generated_tokens == refs[sid], f"{sid} corrupted by early completion"
    assert tiny_engine.paged_cache.num_free_blocks() == tiny_engine.paged_cache.num_blocks


# ── §6.7 deterministic greedy is repeatable ──────────────────────────────────

def test_deterministic_greedy_repeatable(tiny_engine):
    prompt, n = "Neural networks learn from data", 8
    out1 = _run_single_via_worker(tiny_engine, prompt, n)
    out2 = _run_single_via_worker(tiny_engine, prompt, n)
    assert out1 == out2, "greedy generation is not deterministic across runs"
    assert len(out1) == n


# ── sequence identity: a token for A is never assigned to B ──────────────────

def test_sequence_identity_preserved_under_batching(tiny_engine):
    """With distinct prompts, batched outputs must each equal their own solo
    reference — proving no token/KV bleed across sequence identities."""
    a = ("The capital of France is", 7)
    b = ("A story about a brave knight", 7)
    ind_a = _run_single_via_worker(tiny_engine, *a)
    ind_b = _run_single_via_worker(tiny_engine, *b)
    assert ind_a != ind_b, "test prompts should diverge (sanity)"

    tiny_engine.clear_kv_caches()
    worker, sched = _make_worker(tiny_engine)
    sa = _seq(tiny_engine, "A", *a)
    sb = _seq(tiny_engine, "B", *b)
    sched.submit(sa)
    sched.submit(sb)
    _run_to_completion(worker, sched)

    assert sa.generated_tokens == ind_a
    assert sb.generated_tokens == ind_b
