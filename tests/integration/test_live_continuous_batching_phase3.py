"""Phase 3 Step 3 — LIVE WorkerLoop continuous-batching proof (model-marked).

Drives the REAL production control flow deterministically via the existing
public ``WorkerLoop.step_once()`` entry point:

    Scheduler.submit -> WorkerLoop.step_once -> Scheduler.step (admit/evict)
    -> InferenceEngine.prefill_logits / decode_step -> PagedKVCache (physical KV)
    -> per-sequence sample_token -> TokenEvent / StepEvent instrumentation

Nothing bypasses the worker. Ownership is derived ONLY from PagedKVCache's own
state (ownership_map / blocks_for_sequence / owner_of / _free_blocks) — no
parallel bookkeeping.

Correctness reference is the INDEPENDENT Hugging Face ``model.generate`` greedy
result (and the engine's ``prefill_logits`` path, which equals HF). We never
change the reference to match the worker.

Note on event capture: when the worker is driven via ``step_once()`` without a
running asyncio loop, ``_emit_event`` intentionally no-ops (production sets the
loop via ``start()``). So output correctness is read from the authoritative
``Sequence.generated_tokens``, and membership from the real ``step_log``.

Marked ``model``; deselect with ``pytest -m "not model"``.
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
from src.engine.worker import WorkerLoop
from src.kv_cache.manager import KVCacheManager
from src.scheduler.policy import FIFOPolicy
from src.scheduler.request import Sequence, SamplingParams
from src.scheduler.scheduler import Scheduler

MODEL = os.environ.get("TEST_MODEL", "gpt2")
GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


# ── Fixtures / helpers ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def engine():
    try:
        eng = InferenceEngine(MODEL, "fp16")
        eng._kv_num_blocks = 64      # small pool -> fragmentation/reuse reachable
        eng._kv_block_size = 16
        eng.load()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Could not load model {MODEL!r}: {e}")
    return eng


def _make_worker(engine):
    """Real Scheduler + WorkerLoop wired exactly like production (app.get_worker)."""
    kv = KVCacheManager(total_pages=64, block_size=16)
    sched = Scheduler(kv_manager=kv, policy=FIFOPolicy(), max_batch_size=8,
                      on_evict=engine.evict_kv_cache)
    return WorkerLoop(scheduler=sched, engine=engine), sched


def _seq(engine, sid, prompt, max_tokens, sampling=GREEDY):
    return Sequence(id=sid, prompt_tokens=engine.tokenize(prompt),
                    max_tokens=max_tokens, sampling_params=sampling, arrival_time=0.0)


def _hf_greedy(engine, prompt, n_tokens):
    """Independent correctness reference: Hugging Face greedy generation."""
    toks = engine.tokenize(prompt)
    ids = torch.tensor([toks])
    attn = torch.ones(1, len(toks), dtype=torch.long)
    with torch.no_grad():
        gen = engine.model.generate(
            ids, attention_mask=attn, max_new_tokens=n_tokens, do_sample=False,
            pad_token_id=engine.tokenizer.eos_token_id,
        )
    return gen[0, len(toks):].tolist()


def _engine_greedy_reference(engine, prompt, n_tokens):
    """Engine prefill_logits + decode reference (equals HF; used for isolation)."""
    engine.clear_kv_caches()
    s = Sequence(id="ref", prompt_tokens=engine.tokenize(prompt), max_tokens=n_tokens,
                 sampling_params=GREEDY)
    engine.paged_cache.allocate(s.id, 0)
    logits = engine.prefill_logits([s])
    out = [sample_token(logits[s.id], 0.0, 1.0)]
    s.append_token(out[0])
    for _ in range(n_tokens - 1):
        t = engine.decode_step([s])[s.id]
        out.append(t)
        s.append_token(t)
    engine.evict_kv_cache(s.id)
    return out


def assert_kv_ownership_invariant(engine, live_ids):
    """Derive and assert physical-ownership invariants from PagedKVCache ITSELF."""
    pc = engine.paged_cache
    omap = pc.ownership_map()
    free = set(pc._free_blocks)
    owned = list(omap.keys())
    assert len(owned) == len(set(owned)), "a physical block has >1 owner"
    assert free.isdisjoint(set(owned)), "a block is both free and owned"
    assert len(free) + len(owned) == pc.num_blocks, "free+owned != capacity"
    seen: dict[int, str] = {}
    for sid in live_ids:
        if not pc.has_sequence(sid):
            continue
        for logical, blk in enumerate(pc.blocks_for_sequence(sid)):
            assert pc.owner_of(blk) == sid
            assert pc.logical_index_of(blk) == logical
            assert blk not in free, f"live seq {sid} holds free block {blk}"
            assert blk not in seen, f"block {blk} shared by {seen.get(blk)} and {sid}"
            seen[blk] = sid


def _run_to_completion(worker, sched, engine, max_steps=200, invariant=True):
    for _ in range(max_steps):
        evt = worker.step_once()
        if invariant and evt is not None:
            assert_kv_ownership_invariant(engine, frozenset(evt.active_ids))
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break


# ── A. single worker first-token vs Hugging Face ─────────────────────────────

def test_A_single_worker_matches_huggingface(engine):
    n = 8
    prompt = "The capital of France is"
    hf = _hf_greedy(engine, prompt, n)

    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    s = _seq(engine, "A", prompt, max_tokens=n)
    sched.submit(s)
    _run_to_completion(worker, sched, engine)

    assert s.generated_tokens == hf, "live WorkerLoop output != Hugging Face greedy"
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks


# ── F. KV length invariant (no prompt token inserted twice) ──────────────────

def test_F_kv_length_progression(engine):
    prompt = "Once upon a time in a land"
    n = 5
    toks = engine.tokenize(prompt)
    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    s = _seq(engine, "A", prompt, max_tokens=n)
    sched.submit(s)

    lengths = []
    for _ in range(40):
        evt = worker.step_once()
        if engine.paged_cache.has_sequence("A"):
            lengths.append(engine.paged_cache.sequence_length("A"))
        if evt is None and sched.active_batch_size() == 0:
            break

    # After prefill step: KV length == prompt length. Then +1 per generated token.
    assert lengths[0] == len(toks), f"after prefill KV len {lengths[0]} != prompt len {len(toks)}"
    assert lengths[1] == len(toks) + 1, "first generated token must advance KV by exactly 1"
    # strictly increasing by 1 while decoding
    for a, b in zip(lengths, lengths[1:]):
        assert b == a + 1, f"KV length jumped from {a} to {b} (double-insert?)"


# ── B. multi-sequence live batch vs isolated references ──────────────────────

def test_B_multi_sequence_live_batch_matches_reference(engine):
    prompts = {
        "A": ("The capital of France is", 6),
        "B": ("Once upon a time in a land", 9),
        "C": ("Machine learning models can", 7),
    }
    refs = {sid: _hf_greedy(engine, p, n) for sid, (p, n) in prompts.items()}

    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    seqs = {sid: _seq(engine, sid, p, n) for sid, (p, n) in prompts.items()}
    for s in seqs.values():
        sched.submit(s)
    _run_to_completion(worker, sched, engine)

    for sid in prompts:
        assert seqs[sid].generated_tokens == refs[sid], \
            f"live-worker output for {sid} != HF greedy reference"
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks


# ── C. early completion + changing membership + survivors correct ────────────

def test_C_early_completion_membership_and_survivors(engine):
    prompts = {
        "A": ("The capital of France is", 3),    # finishes earliest
        "B": ("Once upon a time in a land far", 10),
        "C": ("Machine learning models can", 8),
    }
    refs = {sid: _hf_greedy(engine, p, n) for sid, (p, n) in prompts.items()}

    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    seqs = {}
    # A,B start together; C joins mid-decode.
    for sid in ("A", "B"):
        p, n = prompts[sid]
        seqs[sid] = _seq(engine, sid, p, n)
        sched.submit(seqs[sid])

    membership: list[tuple[int, frozenset]] = []

    def drive():
        evt = worker.step_once()
        if evt is not None:
            membership.append((evt.step, frozenset(evt.active_ids)))
            assert_kv_ownership_invariant(engine, frozenset(evt.active_ids))
        return evt

    for _ in range(3):
        drive()
    p, n = prompts["C"]
    seqs["C"] = _seq(engine, "C", p, n)
    sched.submit(seqs["C"])
    for _ in range(200):
        evt = drive()
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    timelines = [ids for _, ids in membership]
    # membership actually changes over time
    assert len(set(timelines)) >= 2, "batch membership never changed"
    # C joined after A,B were already active
    ab_only = [step for step, ids in membership if ids == frozenset({"A", "B"})]
    c_steps = [step for step, ids in membership if "C" in ids]
    assert ab_only and c_steps and min(c_steps) > min(ab_only), "C did not join mid-decode"
    # A (shortest) completed while B still decoding -> a step with B and not A
    b_without_a = [step for step, ids in membership if "B" in ids and "A" not in ids]
    assert b_without_a, "expected B to keep decoding after A completed"
    # a completed sequence is never decoded again: once A absent, it never reappears
    first_a_absent = min((step for step, ids in membership if "A" not in ids), default=None)
    if first_a_absent is not None:
        assert all("A" not in ids for step, ids in membership if step >= first_a_absent), \
            "A reappeared in the batch after completing"

    # outputs correct for all
    for sid in prompts:
        assert seqs[sid].generated_tokens == refs[sid], f"{sid} output wrong under early completion"
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks


# ── D. fragmentation + reuse without contamination (live) ────────────────────

def test_D_fragmentation_reuse_no_contamination(engine):
    ref_b = _hf_greedy(engine, "In a distant future the world had", 14)
    ref_c = _hf_greedy(engine, "Neural networks learn from", 8)

    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    a = _seq(engine, "A", "The capital of France is", max_tokens=3)   # finishes first
    b = _seq(engine, "B", "In a distant future the world had", max_tokens=14)
    sched.submit(a)
    sched.submit(b)

    a_blocks_seen: set[int] = set()
    for _ in range(40):
        evt = worker.step_once()
        if evt is not None:
            assert_kv_ownership_invariant(engine, frozenset(evt.active_ids))
        if engine.paged_cache.has_sequence("A"):
            a_blocks_seen |= set(engine.paged_cache.blocks_for_sequence("A"))
        if not any(s.id == "A" for s in sched.get_active_batch()) and \
           not engine.paged_cache.has_sequence("A"):
            break
    assert a_blocks_seen, "A never owned physical blocks"
    assert a_blocks_seen & set(engine.paged_cache._free_blocks), \
        "A's blocks were not returned to the free pool"

    # Admit C; it should reuse some of A's freed blocks while B keeps decoding.
    c = _seq(engine, "C", "Neural networks learn from", max_tokens=8)
    sched.submit(c)
    c_blocks_seen: set[int] = set()
    for _ in range(200):
        evt = worker.step_once()
        if evt is not None:
            assert_kv_ownership_invariant(engine, frozenset(evt.active_ids))
        if engine.paged_cache.has_sequence("C"):
            c_blocks_seen |= set(engine.paged_cache.blocks_for_sequence("C"))
        if evt is None and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break

    assert c_blocks_seen & a_blocks_seen, "C did not reuse any of A's freed physical blocks"
    assert b.generated_tokens == ref_b, "survivor B corrupted by A completion / C reuse"
    assert c.generated_tokens == ref_c, "C output corrupted by reusing A's physical blocks"
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks


# ── E. per-sequence sampling isolation (live, mixed params) ──────────────────

def test_E_sampling_isolation_live(engine):
    greedy_prompt = "The capital of France is"
    ref_greedy = _hf_greedy(engine, greedy_prompt, 6)

    engine.clear_kv_caches()
    worker, sched = _make_worker(engine)
    g = _seq(engine, "G", greedy_prompt, max_tokens=6, sampling=SamplingParams(0.0, 1.0))
    torch.manual_seed(1234)
    r = _seq(engine, "R", "A story about a dragon", max_tokens=6,
             sampling=SamplingParams(temperature=0.8, top_p=0.95))
    assert g.sampling_params.temperature == 0.0
    assert r.sampling_params.temperature == 0.8

    sched.submit(g)
    sched.submit(r)
    _run_to_completion(worker, sched, engine)

    # greedy neighbour unaffected by the stochastic sequence in the same batch
    assert g.generated_tokens == ref_greedy, \
        "greedy sequence perturbed by a differently-sampled batch neighbour"
    assert len(r.generated_tokens) >= 1
    assert all(isinstance(t, int) for t in r.generated_tokens)
    assert engine.paged_cache.num_free_blocks() == engine.paged_cache.num_blocks
