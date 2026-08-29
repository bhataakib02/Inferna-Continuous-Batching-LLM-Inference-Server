"""Phase 5 §15 — Model-runtime test suite (REAL tiny CPU model).

Proves the model-runtime leg of the end-to-end path with a real Hugging Face
causal LM (gpt2 / TEST_MODEL) executing on CPU — NOT a mock:

  * model loads via the real ``InferenceEngine`` and reports device/dtype,
  * a single forward pass actually executes and produces real logits,
  * ``prefill_logits`` runs one batched forward and writes physical KV,
  * ``decode_step`` runs one batched forward and advances physical KV by one,
  * outputs equal an INDEPENDENT Hugging Face ``model.generate`` greedy run.

If the tiny model cannot be obtained (no cache + no network), the shared
``tiny_engine`` fixture skips cleanly (§13). Marked ``model`` so it is excluded
by ``pytest -m "not model"``.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.model

from src.engine.sampling import sample_token
from src.scheduler.request import Sequence, SamplingParams

GREEDY = SamplingParams(temperature=0.0, top_p=1.0)


def _hf_greedy(engine, prompt: str, n_tokens: int) -> list[int]:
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


# ── model loads & CPU execution ──────────────────────────────────────────────

def test_model_loads_real_and_reports_device(tiny_engine):
    """The engine loaded a REAL model with a real device/dtype (no mock)."""
    assert tiny_engine.is_loaded is True
    assert tiny_engine.model is not None
    assert tiny_engine.tokenizer is not None
    # CPU-only environment: device must be cpu (never a silent CUDA->CPU claim).
    assert str(tiny_engine.device) == "cpu"
    # Physical KV store exists with real model dims.
    num_layers, n_kv_heads, head_dim = tiny_engine._model_dims()
    assert num_layers > 0 and n_kv_heads > 0 and head_dim > 0
    assert tiny_engine.paged_cache is not None
    assert tiny_engine.paged_cache.num_layers == num_layers


def test_single_forward_pass_produces_real_logits(tiny_engine):
    """A single raw forward pass actually executes and yields a real logits
    tensor of shape (batch, seq, vocab) — proving the model runs, not a stub."""
    toks = tiny_engine.tokenize("The capital of France is")
    ids = torch.tensor([toks])
    attn = torch.ones(1, len(toks), dtype=torch.long)
    with torch.no_grad():
        out = tiny_engine.model(input_ids=ids, attention_mask=attn, use_cache=True)
    assert out.logits.shape[0] == 1
    assert out.logits.shape[1] == len(toks)
    assert out.logits.shape[2] == tiny_engine.model.config.vocab_size
    assert out.logits.dtype in (torch.float32, torch.float16, torch.bfloat16)
    # A real distribution: argmax is a valid token id.
    nxt = int(torch.argmax(out.logits[0, -1, :]))
    assert 0 <= nxt < tiny_engine.model.config.vocab_size


# ── prefill ──────────────────────────────────────────────────────────────────

def test_prefill_executes_and_writes_physical_kv(tiny_engine):
    """prefill_logits runs one real forward, writes physical KV equal to the
    prompt length, and returns real last-token logits per sequence."""
    tiny_engine.clear_kv_caches()
    prompt = "Machine learning models can"
    toks = tiny_engine.tokenize(prompt)
    seq = Sequence(id="p1", prompt_tokens=toks, max_tokens=4, sampling_params=GREEDY)
    tiny_engine.paged_cache.allocate(seq.id, 0)

    logits = tiny_engine.prefill_logits([seq])

    assert seq.id in logits
    assert logits[seq.id].shape[-1] == tiny_engine.model.config.vocab_size
    # KV length after prefill == prompt length (no double-insert).
    assert tiny_engine.paged_cache.sequence_length(seq.id) == len(toks)
    tiny_engine.evict_kv_cache(seq.id)
    assert not tiny_engine.paged_cache.has_sequence(seq.id)


# ── decode ───────────────────────────────────────────────────────────────────

def test_decode_step_advances_kv_by_one(tiny_engine):
    """One decode_step runs a real forward, returns a next-token id, and grows
    physical KV by exactly one."""
    tiny_engine.clear_kv_caches()
    toks = tiny_engine.tokenize("Once upon a time in a land")
    seq = Sequence(id="d1", prompt_tokens=toks, max_tokens=4, sampling_params=GREEDY)
    tiny_engine.paged_cache.allocate(seq.id, 0)

    logits = tiny_engine.prefill_logits([seq])
    first = sample_token(logits[seq.id], 0.0, 1.0)
    seq.append_token(first)
    len_after_prefill = tiny_engine.paged_cache.sequence_length(seq.id)

    res = tiny_engine.decode_step([seq])
    assert seq.id in res and isinstance(res[seq.id], int)
    assert tiny_engine.paged_cache.sequence_length(seq.id) == len_after_prefill + 1
    tiny_engine.evict_kv_cache(seq.id)


def test_runtime_greedy_equals_huggingface(tiny_engine):
    """The engine's prefill+decode greedy path equals an INDEPENDENT Hugging
    Face greedy generation — the runtime executes the real model correctly."""
    tiny_engine.clear_kv_caches()
    prompt = "The capital of France is"
    n = 8
    ref = _hf_greedy(tiny_engine, prompt, n)

    seq = Sequence(id="g1", prompt_tokens=tiny_engine.tokenize(prompt),
                   max_tokens=n, sampling_params=GREEDY)
    tiny_engine.paged_cache.allocate(seq.id, 0)
    logits = tiny_engine.prefill_logits([seq])
    out = [sample_token(logits[seq.id], 0.0, 1.0)]
    seq.append_token(out[0])
    for _ in range(n - 1):
        t = tiny_engine.decode_step([seq])[seq.id]
        out.append(t)
        seq.append_token(t)
    tiny_engine.evict_kv_cache(seq.id)

    assert out == ref, "engine runtime greedy output != Hugging Face greedy"
    assert tiny_engine.paged_cache.num_free_blocks() == tiny_engine.paged_cache.num_blocks
