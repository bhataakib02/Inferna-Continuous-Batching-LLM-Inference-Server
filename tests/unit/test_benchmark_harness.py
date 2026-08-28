"""Smoke tests for the benchmark harness — per docs/TESTING.md §5.

Tests workload generation and report writing without needing a live server.
Lightweight enough to run in CI to catch load-test-harness regressions.
"""

import json
import time
import tempfile
from pathlib import Path

import numpy as np
import pytest

from benchmarks.load_test import (
    SimulatedRequest,
    BenchmarkReport,
    RequestResult,
    generate_workload,
    make_prompt_len_dist,
    make_output_len_dist,
    write_report,
)


class TestWorkloadGeneration:
    def test_generates_correct_number_of_requests(self):
        """generate_workload produces exactly n_requests entries."""
        rng = np.random.default_rng(42)
        workload = generate_workload(
            n_requests=50,
            arrival_pattern="poisson",
            rate_per_sec=10.0,
            prompt_len_dist=make_prompt_len_dist(rng),
            output_len_dist=make_output_len_dist(rng),
            seed=42,
        )
        assert len(workload) == 50

    def test_arrival_offsets_are_monotonically_increasing(self):
        """Arrival offsets are in non-decreasing order."""
        rng = np.random.default_rng(42)
        workload = generate_workload(
            n_requests=100,
            arrival_pattern="poisson",
            rate_per_sec=20.0,
            prompt_len_dist=make_prompt_len_dist(rng),
            output_len_dist=make_output_len_dist(rng),
            seed=42,
        )
        offsets = [r.arrival_offset_s for r in workload]
        assert offsets == sorted(offsets)

    def test_constant_arrival_produces_uniform_spacing(self):
        """Constant arrival pattern produces evenly-spaced requests."""
        rng = np.random.default_rng(42)
        workload = generate_workload(
            n_requests=10,
            arrival_pattern="constant",
            rate_per_sec=5.0,
            prompt_len_dist=make_prompt_len_dist(rng),
            output_len_dist=make_output_len_dist(rng),
            seed=42,
        )
        offsets = [r.arrival_offset_s for r in workload]
        # Inter-arrival should be 1/5 = 0.2s
        for i in range(1, len(offsets)):
            assert abs((offsets[i] - offsets[i - 1]) - 0.2) < 1e-6

    def test_reproducible_with_same_seed(self):
        """Same seed produces identical workload."""
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        w1 = generate_workload(20, "poisson", 10.0, make_prompt_len_dist(rng1), make_output_len_dist(rng1), seed=123)
        w2 = generate_workload(20, "poisson", 10.0, make_prompt_len_dist(rng2), make_output_len_dist(rng2), seed=123)
        for a, b in zip(w1, w2):
            assert a.arrival_offset_s == b.arrival_offset_s
            assert a.prompt_len == b.prompt_len
            assert a.output_len == b.output_len

    def test_different_seeds_produce_different_workloads(self):
        """Different seeds produce different workloads."""
        rng1 = np.random.default_rng(1)
        rng2 = np.random.default_rng(2)
        w1 = generate_workload(20, "poisson", 10.0, make_prompt_len_dist(rng1), make_output_len_dist(rng1), seed=1)
        w2 = generate_workload(20, "poisson", 10.0, make_prompt_len_dist(rng2), make_output_len_dist(rng2), seed=2)
        # At least some requests should differ
        assert any(a.arrival_offset_s != b.arrival_offset_s for a, b in zip(w1, w2))

    def test_prompt_lengths_within_bounds(self):
        """Generated prompt lengths are within configured bounds."""
        rng = np.random.default_rng(42)
        workload = generate_workload(
            n_requests=200,
            arrival_pattern="poisson",
            rate_per_sec=50.0,
            prompt_len_dist=make_prompt_len_dist(rng, min_len=10, max_len=500),
            output_len_dist=make_output_len_dist(rng),
            seed=42,
        )
        for r in workload:
            assert 10 <= r.prompt_len <= 500


class TestReportWriting:
    def test_writes_required_files(self, tmp_path):
        """write_report creates env.json, summary.json, and raw_events.jsonl."""
        report = BenchmarkReport(
            run_id="test-run",
            config="continuous_batching",
            timestamp="2026-08-26T12:00:00",
            duration_s=10.0,
            n_requests=5,
            n_completed=4,
            n_failed=1,
            throughput_tok_per_s=100.0,
            total_tokens_generated=1000,
            ttft_p50_ms=50.0,
            ttft_p90_ms=80.0,
            ttft_p99_ms=120.0,
            tpot_p50_ms=10.0,
            tpot_p90_ms=15.0,
            tpot_p99_ms=25.0,
            total_latency_p50_ms=200.0,
            total_latency_p90_ms=400.0,
            total_latency_p99_ms=800.0,
            request_results=[
                RequestResult(
                    request_id="req-1",
                    prompt_tokens=10,
                    completion_tokens=20,
                    arrival_time=time.time(),
                    first_token_time=time.time() + 0.05,
                    completion_time=time.time() + 0.2,
                    ttft_ms=50.0,
                    tpot_ms=10.0,
                    total_latency_ms=200.0,
                    finish_reason="eos",
                ),
            ],
        )

        write_report(report, str(tmp_path))

        run_dir = tmp_path / "test-run"
        assert run_dir.exists()
        assert (run_dir / "env.json").exists()
        assert (run_dir / "summary.json").exists()
        assert (run_dir / "raw_events.jsonl").exists()

        # Verify summary content
        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["run_id"] == "test-run"
        assert summary["throughput_tok_per_s"] == 100.0
        assert summary["n_completed"] == 4

    def test_raw_events_is_valid_jsonl(self, tmp_path):
        """raw_events.jsonl contains valid JSON per line."""
        report = BenchmarkReport(
            run_id="jsonl-test",
            config="test",
            timestamp="2026-08-26T12:00:00",
            duration_s=5.0,
            n_requests=2, n_completed=2, n_failed=0,
            throughput_tok_per_s=50.0, total_tokens_generated=100,
            ttft_p50_ms=30.0, ttft_p90_ms=50.0, ttft_p99_ms=80.0,
            tpot_p50_ms=8.0, tpot_p90_ms=12.0, tpot_p99_ms=20.0,
            total_latency_p50_ms=150.0, total_latency_p90_ms=250.0, total_latency_p99_ms=400.0,
            request_results=[
                RequestResult("r1", 10, 20, time.time(), time.time(), time.time(), 50, 10, 200, "eos"),
                RequestResult("r2", 15, 30, time.time(), time.time(), time.time(), 60, 12, 300, "length"),
            ],
        )
        write_report(report, str(tmp_path))

        jsonl_path = tmp_path / "jsonl-test" / "raw_events.jsonl"
        lines = jsonl_path.read_text().strip().split("\n")
        assert len(lines) == 2
        for line in lines:
            data = json.loads(line)
            assert "request_id" in data
            assert "ttft_ms" in data
