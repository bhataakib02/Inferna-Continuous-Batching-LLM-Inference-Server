"""Offline-capable tiny CPU model fixture mechanism (Phase 5 §13).

Provides a single, shared way for the Phase 5 model-marked tests to obtain a
REAL Hugging Face causal LM that:

  * is tiny and CPU-compatible (default ``gpt2``, ~124M — already used by the
    Phase 1B/Phase 3 model tests and already present in the local HF cache),
  * loads deterministically and reasonably fast on CPU,
  * NEVER fabricates outputs — if the weights cannot be obtained the fixture
    SKIPS cleanly rather than substituting a mock, and
  * does NOT force the whole test suite to hit the network on every run: it
    first tries a fully-offline load (local cache only); only if that fails and
    the caller has not forbidden downloads does it fall back to a normal load.

Selection / override:
  * ``TEST_MODEL`` env var overrides the model id/path (matches the existing
    Phase 1B/Phase 3 tests, which already read ``TEST_MODEL`` defaulting to
    ``gpt2``), so a locally-downloaded tiny fixture can be pointed at directly.
  * ``INFERNA_TEST_ALLOW_DOWNLOAD=0`` forces offline-only (local cache / local
    path). This is the "clean mechanism for using a locally available test
    fixture/model" required by §13 when there is no internet access.

Nothing here is imported unless a model-marked test asks for it, so the
non-model suite never pays for transformers/torch import cost through this
module.
"""

from __future__ import annotations

import os

# Disable the TensorFlow import path inside transformers BEFORE it is imported.
# The existing Phase 1B / Phase 3 model tests do the same at module top; doing it
# here too means the shared fixture is self-contained and avoids the protobuf/TF
# import clash observed on some environments.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Default tiny CPU model. gpt2 is already relied upon by the existing
# tests/unit/test_batched_matrix_phase1b.py and
# tests/integration/test_live_continuous_batching_phase3.py (both read
# TEST_MODEL defaulting to "gpt2"), and is present in the local HF cache.
DEFAULT_TEST_MODEL = "gpt2"


def test_model_id() -> str:
    """The tiny model id/path to use for CPU tests (TEST_MODEL override)."""
    return os.environ.get("TEST_MODEL", DEFAULT_TEST_MODEL)


def _download_allowed() -> bool:
    """Whether a network download fallback is permitted (default: yes).

    Set INFERNA_TEST_ALLOW_DOWNLOAD=0 to force offline-only behavior, e.g. in a
    hermetic CI runner or when there is no internet access. When forbidden, the
    loader tries ONLY the local HF cache / local path and skips if not present.
    """
    return os.environ.get("INFERNA_TEST_ALLOW_DOWNLOAD", "1") not in ("0", "false", "False")


def load_tiny_engine(kv_num_blocks: int = 512, kv_block_size: int = 16):
    """Load the tiny CPU model into a REAL ``InferenceEngine``.

    Strategy (§13):
      1. Try an OFFLINE load first (HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1)
         so a cached model / local path is used without touching the network.
      2. If that fails AND downloads are allowed, retry with the network.
      3. If both fail (or downloads forbidden and nothing cached), raise
         ``EngineUnavailable`` so the caller can ``pytest.skip`` cleanly.

    Returns a loaded ``InferenceEngine``. Never returns a mock and never
    fabricates outputs.
    """
    # Local imports: keep transformers/torch cost out of the non-model suite.
    from src.engine.engine import InferenceEngine

    model_id = test_model_id()

    def _try_load(offline: bool):
        prev_hub = os.environ.get("HF_HUB_OFFLINE")
        prev_tf = os.environ.get("TRANSFORMERS_OFFLINE")
        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        try:
            eng = InferenceEngine(model_id, "fp16")
            eng._kv_num_blocks = kv_num_blocks
            eng._kv_block_size = kv_block_size
            eng.load()
            return eng
        finally:
            # Restore prior offline env so we don't leak state across tests.
            if prev_hub is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hub
            if prev_tf is None:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            else:
                os.environ["TRANSFORMERS_OFFLINE"] = prev_tf

    errors: list[str] = []
    # 1) Offline first (cache / local path only).
    try:
        return _try_load(offline=True)
    except Exception as e:  # noqa: BLE001 - we re-raise a typed error below
        errors.append(f"offline load failed: {e}")

    # 2) Network fallback, only if allowed.
    if _download_allowed():
        try:
            return _try_load(offline=False)
        except Exception as e:  # noqa: BLE001
            errors.append(f"online load failed: {e}")

    raise EngineUnavailable(
        f"Could not load tiny test model {model_id!r} "
        f"(download_allowed={_download_allowed()}): " + " | ".join(errors)
    )


class EngineUnavailable(RuntimeError):
    """Raised when the tiny test model cannot be obtained (offline + no cache).

    Callers should translate this into ``pytest.skip`` so CPU-only / no-network
    environments skip cleanly instead of failing or faking a model.
    """
