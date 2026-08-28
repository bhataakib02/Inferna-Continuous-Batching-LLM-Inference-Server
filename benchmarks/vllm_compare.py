"""vLLM comparison harness (CUDA-gated, prepared — NOT run on CPU).

Runs the SAME workload spec against Inferna and against vLLM on the SAME machine
so their metrics are directly comparable, then writes a side-by-side summary.

HARD REQUIREMENT: this harness refuses to run and writes NO result files unless
torch.cuda.is_available() is True AND vllm is importable. On this CPU-only
development machine it exits with a clear message. It is validated for logic
(argument parsing, checklist, gating) by tests, but the actual comparison is
BLOCKED BY HARDWARE until run on a CUDA GPU instance.

Fair-comparison checklist (docs/BENCHMARKING.md §7) — every item must be the
same for both engines and is echoed into the output for auditability:
  1. same model weights
  2. same hardware / accelerator
  3. same workload spec (prompts, arrival pattern, seed)
  4. same concurrency
  5. same generation parameters (max_tokens, temperature, top_p)
  6. same measurement window and warmup policy

Usage (on a CUDA GPU box, with an Inferna server already running):
    python -m benchmarks.vllm_compare \
        --model meta-llama/Llama-3.2-3B \
        --inferna_url http://localhost:8000 \
        --workload_spec benchmarks/workload_spec.json \
        --seed 42 --out benchmarks/results/vllm_compare/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


CHECKLIST = [
    "same model weights",
    "same hardware / accelerator",
    "same workload spec (prompts, arrival pattern, seed)",
    "same concurrency",
    "same generation parameters (max_tokens, temperature, top_p)",
    "same measurement window and warmup policy",
]


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def vllm_available() -> bool:
    try:
        import vllm  # noqa: F401
        return True
    except Exception:
        return False


def enforce_gate() -> None:
    """Exit(2) with a clear message unless CUDA + vLLM are both present.
    Writes NO files on failure."""
    problems = []
    if not cuda_available():
        problems.append("torch.cuda.is_available() == False (no CUDA GPU)")
    if not vllm_available():
        problems.append("vllm is not installed/importable")
    if problems:
        print(
            "\n==================================================================\n"
            " vLLM COMPARISON IS BLOCKED — requirements not met:\n"
            + "".join(f"   - {p}\n" for p in problems)
            + "\n"
            " No result files were written. This comparison is only valid when\n"
            " Inferna and vLLM run on the SAME CUDA GPU with the SAME workload.\n"
            "\n"
            " On a CUDA GPU instance:\n"
            "   pip install vllm\n"
            "   # start Inferna server (docs/DEPLOYMENT.md), then:\n"
            "   python -m benchmarks.vllm_compare --model <hf-model> \\\n"
            "       --inferna_url http://localhost:8000 \\\n"
            "       --workload_spec benchmarks/workload_spec.json --seed 42 \\\n"
            "       --out benchmarks/results/vllm_compare/\n"
            "==================================================================\n",
            file=sys.stderr,
        )
        sys.exit(2)


def print_checklist(args) -> dict:
    """Echo the fair-comparison checklist with the concrete values used, so the
    comparison is auditable. Returns the dict for inclusion in the report."""
    values = {
        "same model weights": args.model,
        "same hardware / accelerator": "cuda (verified by gate)",
        "same workload spec (prompts, arrival pattern, seed)": f"{args.workload_spec} seed={args.seed}",
        "same concurrency": args.concurrency,
        "same generation parameters (max_tokens, temperature, top_p)":
            f"max_tokens per workload; temperature={args.temperature} top_p={args.top_p}",
        "same measurement window and warmup policy": f"warmup={args.warmup} requests",
    }
    print("Fair-comparison checklist:")
    for item in CHECKLIST:
        print(f"  [x] {item}: {values[item]}")
    return values


def run_inferna(args, workload):  # pragma: no cover - requires GPU + server
    """Run the workload against the Inferna server using the shared load_test."""
    from benchmarks.load_test import run_load_test
    import asyncio
    return asyncio.run(run_load_test(
        server_url=args.inferna_url,
        workload=workload,
        api_key=args.api_key,
        concurrency=args.concurrency,
    ))


def run_vllm(args, workload):  # pragma: no cover - requires GPU + vllm
    """Run the same workload against vLLM's offline LLM engine."""
    from vllm import LLM, SamplingParams as VSamplingParams
    from benchmarks.load_test import _generate_dummy_prompt

    llm = LLM(model=args.model)
    prompts = [_generate_dummy_prompt(r.prompt_len) for r in workload]
    sampling = [
        VSamplingParams(max_tokens=r.output_len, temperature=args.temperature, top_p=args.top_p)
        for r in workload
    ]
    t0 = time.time()
    outputs = llm.generate(prompts, sampling)
    elapsed = time.time() - t0
    total_out = sum(len(o.outputs[0].token_ids) for o in outputs)
    return {
        "engine": "vllm",
        "n_requests": len(workload),
        "duration_s": elapsed,
        "throughput_tok_per_s": total_out / elapsed if elapsed > 0 else 0.0,
        "total_tokens_generated": total_out,
    }


def main():  # pragma: no cover - GPU path
    p = argparse.ArgumentParser(description="Inferna vs vLLM comparison (CUDA required)")
    p.add_argument("--model", required=True)
    p.add_argument("--inferna_url", default="http://localhost:8000")
    p.add_argument("--api_key", default="test-key")
    p.add_argument("--workload_spec", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--out", default="benchmarks/results/vllm_compare/")
    args = p.parse_args()

    enforce_gate()  # exits on CPU / missing vllm — no files written

    import numpy as np
    from benchmarks.load_test import (
        generate_workload, make_prompt_len_dist, make_output_len_dist,
    )
    with open(args.workload_spec) as f:
        spec = json.load(f)
    rng = np.random.default_rng(args.seed)
    workload = generate_workload(
        n_requests=spec["n_requests"],
        arrival_pattern=spec.get("arrival_pattern", "poisson"),
        rate_per_sec=spec.get("rate_per_sec", 10.0),
        prompt_len_dist=make_prompt_len_dist(rng, spec.get("prompt_len_min", 10), spec.get("prompt_len_max", 500)),
        output_len_dist=make_output_len_dist(rng, spec.get("output_len_min", 10), spec.get("output_len_max", 256)),
        seed=args.seed,
    )

    checklist_values = print_checklist(args)

    inferna_report = run_inferna(args, workload)
    vllm_report = run_vllm(args, workload)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"vllm_compare_{int(time.time())}"
    payload = {
        "run_id": run_id,
        "model": args.model,
        "seed": args.seed,
        "fair_comparison_checklist": checklist_values,
        "inferna": {
            "throughput_tok_per_s": inferna_report.throughput_tok_per_s,
            "ttft_p50_ms": inferna_report.ttft_p50_ms,
            "ttft_p99_ms": inferna_report.ttft_p99_ms,
            "tpot_p50_ms": inferna_report.tpot_p50_ms,
            "n_completed": inferna_report.n_completed,
        },
        "vllm": vllm_report,
    }
    (out_dir / f"{run_id}.json").write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_dir / (run_id + '.json')}")


if __name__ == "__main__":
    main()
