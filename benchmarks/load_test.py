"""Benchmarking harness for Inferna — load generation, execution, and reporting.

Produces reproducible (seeded) workloads, runs them against a server, and generates
structured reports per docs/BENCHMARKING.md and functions.md §7.

Usage:
    python -m benchmarks.load_test \
        --server_url http://localhost:8000 \
        --config continuous_batching \
        --rate 20 --duration 60 --seed 42 \
        --out benchmarks/results/
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Literal

import httpx
import numpy as np


# ─── Data Models ───────────────────────────────────────────────────────────────


@dataclass
class SimulatedRequest:
    """A single simulated request in a workload."""
    prompt_len: int
    output_len: int
    arrival_offset_s: float


@dataclass
class RequestResult:
    """Timing results for a single completed request."""
    request_id: str
    prompt_tokens: int
    completion_tokens: int
    arrival_time: float
    first_token_time: float
    completion_time: float
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    finish_reason: str
    error: str | None = None


@dataclass
class BenchmarkReport:
    """Aggregated benchmark results."""
    run_id: str
    config: str
    timestamp: str
    duration_s: float
    n_requests: int
    n_completed: int
    n_failed: int
    throughput_tok_per_s: float
    total_tokens_generated: int
    ttft_p50_ms: float
    ttft_p90_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p90_ms: float
    tpot_p99_ms: float
    total_latency_p50_ms: float
    total_latency_p90_ms: float
    total_latency_p99_ms: float
    request_results: list[RequestResult] = field(default_factory=list)


# ─── Workload Generation ──────────────────────────────────────────────────────


def generate_workload(
    n_requests: int,
    arrival_pattern: Literal["constant", "poisson"],
    rate_per_sec: float,
    prompt_len_dist: Callable[[], int],
    output_len_dist: Callable[[], int],
    seed: int = 42,
) -> list[SimulatedRequest]:
    """Produces a reproducible (seeded) workload spec.

    Args:
        n_requests: Total number of requests to generate.
        arrival_pattern: "constant" for fixed inter-arrival or "poisson" for exponential.
        rate_per_sec: Target request rate (requests/second).
        prompt_len_dist: Callable returning a prompt length in tokens.
        output_len_dist: Callable returning a desired output length in tokens.
        seed: Random seed for reproducibility.

    Returns:
        List of SimulatedRequest with deterministic arrival offsets and lengths.
    """
    rng = np.random.default_rng(seed)
    workload: list[SimulatedRequest] = []
    current_time = 0.0

    for _ in range(n_requests):
        # Compute inter-arrival time
        if arrival_pattern == "constant":
            inter_arrival = 1.0 / rate_per_sec
        else:  # poisson
            inter_arrival = rng.exponential(1.0 / rate_per_sec)

        current_time += inter_arrival

        workload.append(SimulatedRequest(
            prompt_len=prompt_len_dist(),
            output_len=output_len_dist(),
            arrival_offset_s=current_time,
        ))

    return workload


def make_prompt_len_dist(rng: np.random.Generator, min_len: int = 10, max_len: int = 500) -> Callable[[], int]:
    """Creates a prompt length distribution (mixture of short/medium/long)."""
    def dist() -> int:
        # 50% short (10-50), 30% medium (50-200), 20% long (200-500)
        bucket = rng.random()
        if bucket < 0.5:
            return int(rng.integers(min(min_len, 10), min(max_len, 50) + 1))
        elif bucket < 0.8:
            return int(rng.integers(min(min_len, 50), min(max_len, 200) + 1))
        else:
            return int(rng.integers(min(min_len, 200), min(max_len, 500) + 1))
    return dist


def make_output_len_dist(rng: np.random.Generator, min_len: int = 10, max_len: int = 256) -> Callable[[], int]:
    """Creates an output length distribution."""
    def dist() -> int:
        bucket = rng.random()
        if bucket < 0.5:
            return int(rng.integers(min(min_len, 10), min(max_len, 50) + 1))
        elif bucket < 0.8:
            return int(rng.integers(min(min_len, 50), min(max_len, 128) + 1))
        else:
            return int(rng.integers(min(min_len, 128), min(max_len, 256) + 1))
    return dist


# ─── Load Test Execution ──────────────────────────────────────────────────────


async def _send_request(
    client: httpx.AsyncClient,
    server_url: str,
    prompt: str,
    max_tokens: int,
    api_key: str,
) -> RequestResult:
    """Sends a single generation request and records timing."""
    arrival_time = time.time()
    request_id = ""
    first_token_time = arrival_time
    error = None
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason = "error"

    try:
        response = await client.post(
            f"{server_url}/generate",
            json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "top_p": 0.9,
                "stream": False,
            },
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=300.0,
        )

        completion_time = time.time()

        if response.status_code == 200:
            data = response.json()
            request_id = data.get("request_id", "")
            prompt_tokens = data.get("prompt_tokens", 0)
            completion_tokens = data.get("completion_tokens", 0)
            finish_reason = data.get("finish_reason", "unknown")
            ttft_ms = data.get("ttft_ms", 0.0)
            first_token_time = arrival_time + ttft_ms / 1000.0
        else:
            error = f"HTTP {response.status_code}: {response.text[:200]}"
            completion_time = time.time()

    except Exception as e:
        error = str(e)
        completion_time = time.time()

    total_latency_ms = (completion_time - arrival_time) * 1000.0
    ttft_ms = (first_token_time - arrival_time) * 1000.0
    tpot_ms = 0.0
    if completion_tokens > 1:
        tpot_ms = (completion_time - first_token_time) * 1000.0 / (completion_tokens - 1)

    return RequestResult(
        request_id=request_id or str(uuid.uuid4()),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        arrival_time=arrival_time,
        first_token_time=first_token_time,
        completion_time=completion_time,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_latency_ms=total_latency_ms,
        finish_reason=finish_reason,
        error=error,
    )


def _generate_dummy_prompt(token_count: int) -> str:
    """Generates a dummy prompt of approximately token_count tokens."""
    # Rough approximation: 1 token ≈ 4 chars for English text
    words = ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog"]
    # ~1.3 tokens per word on average
    n_words = max(1, int(token_count / 1.3))
    rng = np.random.default_rng(token_count)
    prompt_words = rng.choice(words, size=n_words)
    return " ".join(prompt_words)


async def run_load_test(
    server_url: str,
    workload: list[SimulatedRequest],
    api_key: str = "test-key",
    concurrency: int = 32,
) -> BenchmarkReport:
    """Runs the load test against the server, respecting arrival timing.

    Args:
        server_url: Base URL of the Inferna server.
        workload: List of SimulatedRequest defining the workload.
        api_key: API key for authentication.
        concurrency: Max concurrent requests.

    Returns:
        BenchmarkReport with aggregated results.
    """
    run_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    semaphore = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []

    async def send_with_timing(req: SimulatedRequest):
        # Wait until arrival time
        elapsed = time.time() - start_time
        wait = req.arrival_offset_s - elapsed
        if wait > 0:
            await asyncio.sleep(wait)

        async with semaphore:
            prompt = _generate_dummy_prompt(req.prompt_len)
            result = await _send_request(
                client, server_url, prompt, req.output_len, api_key
            )
            results.append(result)

    async with httpx.AsyncClient() as client:
        tasks = [send_with_timing(req) for req in workload]
        await asyncio.gather(*tasks, return_exceptions=True)

    end_time = time.time()
    duration_s = end_time - start_time

    # Compute statistics
    completed = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]

    ttft_values = [r.ttft_ms for r in completed if r.ttft_ms > 0]
    tpot_values = [r.tpot_ms for r in completed if r.tpot_ms > 0]
    latency_values = [r.total_latency_ms for r in completed]
    total_tokens = sum(r.completion_tokens for r in completed)

    def percentile(data: list[float], p: float) -> float:
        if not data:
            return 0.0
        return float(np.percentile(data, p))

    report = BenchmarkReport(
        run_id=run_id,
        config="",  # Set by caller
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        duration_s=duration_s,
        n_requests=len(workload),
        n_completed=len(completed),
        n_failed=len(failed),
        throughput_tok_per_s=total_tokens / duration_s if duration_s > 0 else 0.0,
        total_tokens_generated=total_tokens,
        ttft_p50_ms=percentile(ttft_values, 50),
        ttft_p90_ms=percentile(ttft_values, 90),
        ttft_p99_ms=percentile(ttft_values, 99),
        tpot_p50_ms=percentile(tpot_values, 50),
        tpot_p90_ms=percentile(tpot_values, 90),
        tpot_p99_ms=percentile(tpot_values, 99),
        total_latency_p50_ms=percentile(latency_values, 50),
        total_latency_p90_ms=percentile(latency_values, 90),
        total_latency_p99_ms=percentile(latency_values, 99),
        request_results=results,
    )
    return report


# ─── Report Writing ───────────────────────────────────────────────────────────


def write_report(report: BenchmarkReport, out_dir: str, accelerator: str = "unknown") -> None:
    """Writes results to benchmarks/results/<run_id>/:
    - env.json (hardware/environment, including accelerator label)
    - workload_spec.json (workload config, for reproducibility)
    - summary.json (aggregated metrics)
    - raw_events.jsonl (per-request results)

    Also generates latency_histogram.png and throughput_over_time.png
    if matplotlib is available.
    """
    run_dir = Path(out_dir) / report.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Environment info
    env_info = {
        "accelerator": accelerator,
        "simulated": False,
        "gpu": _get_gpu_info(),
        "cuda_version": _get_cuda_version(),
        "pytorch_version": _get_pytorch_version(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "model": os.environ.get("MODEL_PATH", "unknown"),
        "commit_hash": _get_git_hash(),
        "run_id": report.run_id,
        "timestamp": report.timestamp,
    }
    (run_dir / "env.json").write_text(json.dumps(env_info, indent=2))

    # Summary (without per-request details)
    summary = {
        "run_id": report.run_id,
        "config": report.config,
        "timestamp": report.timestamp,
        "duration_s": round(report.duration_s, 2),
        "n_requests": report.n_requests,
        "n_completed": report.n_completed,
        "n_failed": report.n_failed,
        "throughput_tok_per_s": round(report.throughput_tok_per_s, 2),
        "total_tokens_generated": report.total_tokens_generated,
        "ttft_ms": {
            "p50": round(report.ttft_p50_ms, 2),
            "p90": round(report.ttft_p90_ms, 2),
            "p99": round(report.ttft_p99_ms, 2),
        },
        "tpot_ms": {
            "p50": round(report.tpot_p50_ms, 2),
            "p90": round(report.tpot_p90_ms, 2),
            "p99": round(report.tpot_p99_ms, 2),
        },
        "total_latency_ms": {
            "p50": round(report.total_latency_p50_ms, 2),
            "p90": round(report.total_latency_p90_ms, 2),
            "p99": round(report.total_latency_p99_ms, 2),
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # Raw events (JSONL)
    with open(run_dir / "raw_events.jsonl", "w") as f:
        for r in report.request_results:
            f.write(json.dumps(asdict(r)) + "\n")

    # Try to generate plots
    _generate_plots(report, run_dir)

    print(f"Report written to: {run_dir}")
    print(f"  Throughput: {report.throughput_tok_per_s:.1f} tok/s")
    print(f"  TTFT p50/p90/p99: {report.ttft_p50_ms:.1f}/{report.ttft_p90_ms:.1f}/{report.ttft_p99_ms:.1f} ms")
    print(f"  TPOT p50/p90/p99: {report.tpot_p50_ms:.1f}/{report.tpot_p90_ms:.1f}/{report.tpot_p99_ms:.1f} ms")
    print(f"  Completed: {report.n_completed}/{report.n_requests} ({report.n_failed} failed)")


def _generate_plots(report: BenchmarkReport, run_dir: Path) -> None:
    """Generates latency histogram and throughput-over-time plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        completed = [r for r in report.request_results if r.error is None]
        if not completed:
            return

        # Latency histogram
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        ttft_values = [r.ttft_ms for r in completed if r.ttft_ms > 0]
        if ttft_values:
            axes[0].hist(ttft_values, bins=30, alpha=0.7, color="steelblue")
            axes[0].axvline(np.percentile(ttft_values, 99), color="red", linestyle="--", label="p99")
            axes[0].set_xlabel("TTFT (ms)")
            axes[0].set_ylabel("Count")
            axes[0].set_title("Time to First Token")
            axes[0].legend()

        latency_values = [r.total_latency_ms for r in completed]
        if latency_values:
            axes[1].hist(latency_values, bins=30, alpha=0.7, color="darkorange")
            axes[1].axvline(np.percentile(latency_values, 99), color="red", linestyle="--", label="p99")
            axes[1].set_xlabel("Total Latency (ms)")
            axes[1].set_ylabel("Count")
            axes[1].set_title("End-to-End Latency")
            axes[1].legend()

        plt.tight_layout()
        plt.savefig(run_dir / "latency_histogram.png", dpi=100)
        plt.close()

        # Throughput over time (1-second windows)
        if completed:
            start = min(r.arrival_time for r in completed)
            times = [(r.completion_time - start) for r in completed]
            tokens = [r.completion_tokens for r in completed]

            max_time = max(times) if times else 1.0
            window_size = 1.0  # 1-second windows
            n_windows = int(math.ceil(max_time / window_size))

            throughput_timeline = []
            for i in range(n_windows):
                t_start = i * window_size
                t_end = (i + 1) * window_size
                window_tokens = sum(
                    t for t, ct in zip(tokens, times)
                    if t_start <= ct < t_end
                )
                throughput_timeline.append(window_tokens / window_size)

            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(
                [i * window_size for i in range(n_windows)],
                throughput_timeline,
                color="green",
                linewidth=1.5,
            )
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Tokens/s")
            ax.set_title("Throughput Over Time")
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(run_dir / "throughput_over_time.png", dpi=100)
            plt.close()

    except ImportError:
        # matplotlib not available — skip plots
        pass


def _get_gpu_info() -> str:
    """Attempts to get GPU info via nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _get_cuda_version() -> str:
    try:
        import torch
        return torch.version.cuda or "N/A"
    except ImportError:
        return "N/A"


def _get_pytorch_version() -> str:
    try:
        import torch
        return torch.__version__
    except ImportError:
        return "N/A"


def _get_git_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip()[:12] if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


# ─── GPU gate ──────────────────────────────────────────────────────────────────

GPU_REQUIRED_MESSAGE = (
    "\n"
    "==================================================================\n"
    " REAL BENCHMARKS REQUIRE A CUDA GPU\n"
    "==================================================================\n"
    " torch.cuda.is_available() == False on this machine.\n"
    "\n"
    " Inferna's published/target benchmark numbers are GPU numbers.\n"
    " Running this harness on CPU would produce CPU-only measurements\n"
    " that are NOT comparable and MUST NOT be recorded as real results.\n"
    "\n"
    " This command has therefore refused to run and wrote NO result files.\n"
    "\n"
    " To run real benchmarks, copy the repo to a CUDA GPU instance and run:\n"
    "\n"
    "   # 1. install runtime deps (includes CUDA torch, bitsandbytes)\n"
    "   pip install -r requirements.txt\n"
    "   # 2. start the server (see docs/DEPLOYMENT.md)\n"
    "   MODEL_PATH=<hf-model> QUANTIZATION=fp16 \\\n"
    "       uvicorn src.api.app:app --host 0.0.0.0 --port 8000\n"
    "   # 3. run each config x3 with the same seed/workload:\n"
    "   for cfg in baseline static_batching continuous_batching int8 int4; do\n"
    "     for i in 0 1 2; do\n"
    "       python -m benchmarks.load_test --config $cfg \\\n"
    "         --workload_spec benchmarks/workload_spec.json \\\n"
    "         --seed 42 --out benchmarks/results/\n"
    "     done\n"
    "   done\n"
    "\n"
    " To intentionally benchmark CPU behaviour (NOT a GPU result), pass\n"
    " --allow-cpu; such runs are tagged accelerator=cpu in env.json.\n"
    "==================================================================\n"
)


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def enforce_gpu_gate(allow_cpu: bool) -> str:
    """Return the accelerator label ('cuda' or 'cpu'), or exit(2) with a clear
    message if CUDA is unavailable and CPU was not explicitly allowed.

    Never writes result files when it exits — the caller must call this BEFORE
    running any benchmark.
    """
    if cuda_available():
        return "cuda"
    if allow_cpu:
        print("WARNING: running benchmark on CPU (--allow-cpu). "
              "These are NOT GPU results and are tagged accelerator=cpu.",
              file=sys.stderr)
        return "cpu"
    print(GPU_REQUIRED_MESSAGE, file=sys.stderr)
    sys.exit(2)


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Inferna Benchmark Harness — load generation and reporting"
    )
    parser.add_argument("--server_url", default="http://localhost:8000", help="Server base URL")
    parser.add_argument("--api_key", default=os.environ.get("API_KEY", "change-me-before-deploying"))
    parser.add_argument("--config", default="continuous_batching",
                        choices=["baseline", "static_batching", "continuous_batching", "int8", "int4"],
                        help="Configuration label for this run")
    parser.add_argument("--n_requests", type=int, default=100, help="Number of requests")
    parser.add_argument("--rate", type=float, default=10.0, help="Requests per second")
    parser.add_argument("--duration", type=float, default=None,
                        help="Override: compute n_requests from rate * duration")
    parser.add_argument("--arrival", default="poisson", choices=["constant", "poisson"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--out", default="benchmarks/results/", help="Output directory")
    parser.add_argument("--workload_spec", default=None, help="Path to workload_spec.json (overrides defaults)")
    parser.add_argument("--allow-cpu", dest="allow_cpu", action="store_true",
                        help="Permit running on CPU (results tagged accelerator=cpu; NOT GPU results)")

    args = parser.parse_args()

    # GPU gate: refuse to produce results on CPU unless explicitly allowed.
    # Must happen BEFORE any workload runs or files are written.
    accelerator = enforce_gpu_gate(args.allow_cpu)

    if args.duration:
        args.n_requests = int(args.rate * args.duration)

    print(f"Inferna Benchmark — {args.config}")
    print(f"  Server: {args.server_url}")
    print(f"  Requests: {args.n_requests} @ {args.rate} req/s ({args.arrival} arrival)")
    print(f"  Seed: {args.seed}, Concurrency: {args.concurrency}")
    print()

    # Load or create workload spec
    rng = np.random.default_rng(args.seed)

    if args.workload_spec:
        with open(args.workload_spec) as f:
            spec = json.load(f)
        prompt_dist = make_prompt_len_dist(
            rng, spec.get("prompt_len_min", 10), spec.get("prompt_len_max", 500)
        )
        output_dist = make_output_len_dist(
            rng, spec.get("output_len_min", 10), spec.get("output_len_max", 256)
        )
    else:
        prompt_dist = make_prompt_len_dist(rng)
        output_dist = make_output_len_dist(rng)

    # Generate workload
    workload = generate_workload(
        n_requests=args.n_requests,
        arrival_pattern=args.arrival,
        rate_per_sec=args.rate,
        prompt_len_dist=prompt_dist,
        output_len_dist=output_dist,
        seed=args.seed,
    )

    # Save workload spec for reproducibility
    workload_spec = {
        "n_requests": args.n_requests,
        "arrival_pattern": args.arrival,
        "rate_per_sec": args.rate,
        "seed": args.seed,
        "concurrency": args.concurrency,
        "config": args.config,
    }

    # Run the load test
    print("Running load test...")
    report = asyncio.run(run_load_test(
        server_url=args.server_url,
        workload=workload,
        api_key=args.api_key,
        concurrency=args.concurrency,
    ))
    report.config = args.config
    # Make it unmistakable these are real (non-simulated) runs, and never "sim_".
    report.run_id = f"real_{args.config}_{report.run_id}"

    # Write the report
    write_report(report, args.out, accelerator=accelerator)

    # Also save workload spec alongside results
    run_dir = Path(args.out) / report.run_id
    (run_dir / "workload_spec.json").write_text(json.dumps(workload_spec, indent=2))


if __name__ == "__main__":
    main()
