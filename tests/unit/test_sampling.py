"""Unit tests for sampling — per docs/TESTING.md §2."""

import torch
import pytest

from src.engine.sampling import sample_token


class TestSampling:
    def test_temperature_zero_is_deterministic(self):
        """sample_token with temperature=0.0 is deterministic (greedy)
        across repeated calls with the same logits."""
        # Create logits with a clear maximum at index 5
        logits = torch.zeros(100)
        logits[5] = 10.0
        logits[3] = 5.0
        logits[7] = 3.0

        results = set()
        for _ in range(20):
            token = sample_token(logits, temperature=0.0, top_p=1.0)
            results.add(token)

        # Greedy: always picks the argmax
        assert results == {5}

    def test_temperature_zero_picks_argmax(self):
        """With temperature=0, the highest-logit token is always selected."""
        logits = torch.randn(1000)
        expected = int(torch.argmax(logits).item())

        for _ in range(10):
            result = sample_token(logits, temperature=0.0, top_p=1.0)
            assert result == expected

    def test_top_p_excludes_outside_nucleus(self):
        """Top-p filtering excludes tokens outside the nucleus given a
        synthetic logits distribution with a known analytical answer."""
        # Create a distribution where one token has 95% probability after softmax
        # and others share the remaining 5%
        logits = torch.full((10,), -10.0)  # Very low baseline
        logits[0] = 10.0  # Dominant token

        # With top_p=0.9, the dominant token (which has >90% prob) should
        # always be in the nucleus. Other tokens should be filtered out.
        torch.manual_seed(42)
        results = set()
        for _ in range(50):
            token = sample_token(logits, temperature=1.0, top_p=0.9)
            results.add(token)

        # The dominant token should appear; tokens far outside the nucleus should not
        assert 0 in results
        # With such a skewed distribution (token 0 ≈ 99.9%), we should only see token 0
        assert results == {0}

    def test_top_p_1_allows_all_tokens(self):
        """With top_p=1.0, all tokens are candidates (no filtering)."""
        # Uniform-ish distribution
        logits = torch.zeros(10)
        logits[0] = 1.0
        logits[1] = 0.9
        logits[2] = 0.8

        torch.manual_seed(123)
        results = set()
        for _ in range(200):
            token = sample_token(logits, temperature=1.0, top_p=1.0)
            results.add(token)

        # With top_p=1.0, we should eventually see multiple tokens
        assert len(results) > 1

    def test_higher_temperature_increases_entropy(self):
        """Higher temperature should produce more diverse samples."""
        logits = torch.zeros(50)
        logits[0] = 5.0
        logits[1] = 4.0
        logits[2] = 3.0

        # Low temperature — concentrated
        torch.manual_seed(42)
        low_temp_results = set()
        for _ in range(100):
            token = sample_token(logits, temperature=0.1, top_p=1.0)
            low_temp_results.add(token)

        # High temperature — more spread out
        torch.manual_seed(42)
        high_temp_results = set()
        for _ in range(100):
            token = sample_token(logits, temperature=2.0, top_p=1.0)
            high_temp_results.add(token)

        # Higher temperature should produce more unique tokens
        assert len(high_temp_results) >= len(low_temp_results)

    def test_returns_valid_index(self):
        """Returned token ID is always a valid index into the logits tensor."""
        logits = torch.randn(32000)  # Typical vocab size

        torch.manual_seed(42)
        for _ in range(50):
            token = sample_token(logits, temperature=0.7, top_p=0.9)
            assert 0 <= token < 32000

    def test_deterministic_with_seed(self):
        """Given a fixed random seed, sample_token produces reproducible results."""
        logits = torch.randn(1000)

        torch.manual_seed(42)
        result1 = sample_token(logits, temperature=0.7, top_p=0.9)

        torch.manual_seed(42)
        result2 = sample_token(logits, temperature=0.7, top_p=0.9)

        assert result1 == result2

    def test_narrow_top_p_concentrates_sampling(self):
        """A very small top_p (e.g., 0.1) concentrates sampling on the top token(s)."""
        # Create logits where top 2 tokens dominate
        logits = torch.full((100,), -5.0)
        logits[10] = 5.0  # ~50% after softmax
        logits[20] = 4.5  # ~35% after softmax

        torch.manual_seed(42)
        results = set()
        for _ in range(100):
            token = sample_token(logits, temperature=1.0, top_p=0.1)
            results.add(token)

        # With top_p=0.1, only the very top token(s) should appear
        assert all(t in (10, 20) for t in results)
