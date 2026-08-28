"""Conformance test: InferenceEngine structurally satisfies ModelRuntime.

This is a pure unit test — it does NOT load a model, hit the network, or run
any inference. It only verifies that the existing concrete engine exposes the
exact surface declared by the ``ModelRuntime`` Protocol (Phase 1A seam).

If this test fails, the engine and the protocol have drifted apart and one of
them must be reconciled — that is exactly the "interface inconsistency" signal
we want surfaced early.
"""

from __future__ import annotations

import inspect

import pytest

# The protocol imports only stdlib + typing at runtime, so it is always
# importable. The engine module imports torch/transformers, so guard it.
from src.engine.runtime import ModelRuntime

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.engine.engine import InferenceEngine  # noqa: E402


# The concrete methods/attributes the protocol requires. Kept explicit so a
# rename on either side is caught here rather than silently at runtime.
_REQUIRED_METHODS = (
    "load",
    "tokenize",
    "decode_tokens",
    "prefill",
    "prefill_logits",
    "decode_step",
    "evict_kv_cache",
    "clear_kv_caches",
)
_REQUIRED_ATTRS = (
    "is_loaded",   # property
    "device",      # property
    "paged_cache",  # instance attribute set in __init__
)


def test_engine_class_declares_every_protocol_method():
    """Each required method exists on the class and is callable."""
    for name in _REQUIRED_METHODS:
        assert hasattr(InferenceEngine, name), f"missing method: {name}"
        assert callable(getattr(InferenceEngine, name)), f"not callable: {name}"


def test_engine_class_declares_property_surface():
    """is_loaded and device are exposed (as properties on the class)."""
    for name in ("is_loaded", "device"):
        assert isinstance(getattr(InferenceEngine, name), property), (
            f"{name} should be a property on InferenceEngine"
        )


def test_engine_instance_is_a_model_runtime_without_loading():
    """A freshly constructed engine (NO model load) already satisfies the
    runtime-checkable protocol: it has paged_cache set and all methods."""
    eng = InferenceEngine(model_path="gpt2", quantization="fp16")
    # __init__ must not have loaded a model (no network in this unit test).
    assert eng.is_loaded is False
    # paged_cache attribute exists (None until load()).
    assert hasattr(eng, "paged_cache")
    assert eng.paged_cache is None
    # Structural runtime check.
    assert isinstance(eng, ModelRuntime)


def test_protocol_signatures_match_engine_signatures():
    """The protocol's declared call signatures match the engine's for the
    execution methods that Phase 2 will depend on."""
    for name in ("prefill", "prefill_logits", "decode_step", "evict_kv_cache"):
        proto_sig = inspect.signature(getattr(ModelRuntime, name))
        engine_sig = inspect.signature(getattr(InferenceEngine, name))
        # Compare parameter names excluding 'self'.
        proto_params = [p for p in proto_sig.parameters if p != "self"]
        engine_params = [p for p in engine_sig.parameters if p != "self"]
        assert proto_params == engine_params, (
            f"signature drift on {name}: protocol {proto_params} "
            f"!= engine {engine_params}"
        )
