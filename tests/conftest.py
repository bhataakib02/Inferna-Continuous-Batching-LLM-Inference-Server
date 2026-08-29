"""Shared pytest fixtures for Inferna test suite."""
import pytest


@pytest.fixture
def kv_cache_manager():
    """Creates a KVCacheManager with a small page count for testing."""
    pytest.skip("Not implemented")


@pytest.fixture
def scheduler():
    """Creates a Scheduler with mocked dependencies for testing."""
    pytest.skip("Not implemented")


@pytest.fixture
def sample_sequence():
    """Creates a sample Sequence object for testing."""
    pytest.skip("Not implemented")


@pytest.fixture(scope="session")
def tiny_engine():
    """Session-scoped REAL tiny CPU model (Phase 5 §13).

    Loads gpt2 (or TEST_MODEL) via the offline-capable loader. Skips cleanly if
    the weights cannot be obtained (no cache + no network). Never a mock.

    Model-marked tests depend on this so that a single model load is shared
    across the whole Phase 5 model suite (fast, deterministic on CPU).
    """
    from tests.fixtures.tiny_model import EngineUnavailable, load_tiny_engine

    try:
        eng = load_tiny_engine(kv_num_blocks=512, kv_block_size=16)
    except EngineUnavailable as e:
        pytest.skip(str(e))
    yield eng
    # Release physical KV between sessions (best-effort).
    try:
        eng.clear_kv_caches()
    except Exception:
        pass
