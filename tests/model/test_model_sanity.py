"""Model-in-the-loop tests — per docs/TESTING.md §4.
Run manually or on a GPU-enabled CI runner, not on every commit."""
import pytest


@pytest.mark.gpu
class TestModelSanity:
    def test_generation_produces_output(self):
        """Load the real (small) model and run a handful of generations,
        asserting outputs are non-empty and coherent-length."""
        pytest.skip("Not implemented — requires GPU")

    def test_perplexity_sanity_check(self):
        """Perplexity on the fixed eval set must not regress beyond
        documented tolerance vs. last known-good baseline."""
        pytest.skip("Not implemented — requires GPU")
