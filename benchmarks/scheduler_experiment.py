"""Scheduler experiment harness.

Evaluates the real scheduling policies (FIFO, SJF, fairness-aware) on a set of
reproducible workloads, measuring scheduling-level behaviour: admission order,
queue wait, completion counts, fairness and starvation, and KV utilization.

This harness exercises the REAL Scheduler + KVCacheManager. It does NOT require
a GPU or a model: it models each request's decode as a fixed number of steps
(``output_len``) and advances the scheduler step loop, marking sequences
finished when their step budget is exhausted. This isolates the *scheduling
policy* behaviour from model execution so the comparison is fast, deterministic,
and reproducible.

Metrics that depend on real token latency (TTFT/TPOT in wall-clock ms on GPU)
are NOT produced here — those come from the GPU benchmark harness
(benchmarks/load_test.py). This harness reports step-based / count-based
scheduling metrics, clearly labelled as such.

Usage:
    python -m benchmarks.scheduler_experiment --workload mixed --seed 42
    python -m benchmarks.scheduler_experiment --all --out benchmarks/results/scheduler/
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.kv_cache.manager import KVCacheManager
from src.scheduler.policy import FIFOPolicy, ShortestJobFirstPolicy, FairnessAwarePolicy
from src.scheduler.request import Sequence, SamplingParams, SequenceState
from src.scheduler.scheduler import Scheduler


# ─── Workload definitions ──────────────────────────────────────────────────────

WORKLOADS = {
    # name: (n_requests, prompt_len_range, output_len_range, burst)
    "light": dict(n=20, plen=(10, 40), olen=(10, 40), burst=False),
    "medium": dict(n=60, plen=(20, 120), olen=(20, 80), burst=False),
    "heavy": dict(n=150, plen=(40, 300), olen=(40, 160), burst=False),
    "mixed": dict(n=80, plen=(10, 400), olen=(10, 200), burst=False),
    "burst": dict(n=100, plen=(20, 120), olen=(20, 100), burst=True),
    "sustained": dict(n=200, plen=(20, 120), olen=(20, 100), burst=False),
}

POLICIES = {
    "fifo": FIFOPolicy,
    "sjf": ShortestJobFirstPolicy,
    "fairness": FairnessAwarePolicy,
}


@dataclass
class SimRequest:
    id: str
    prompt_len: int
    output_len: int
    submit_step: int


def build_workload(name: str, seed: int) -> list[SimRequest]:
    spec = WORKLOADS[name]
    rng = np.random.default_rng(seed)
    reqs: list[SimRequest] = []
    for i in range(spec["n"]):
        plen = int(rng.integers(*spec["plen"]))
        olen = int(rng.integers(*spec["olen"]))
        if spec["burst"]:
            submit = (i // 20) * 10  # bursts of 20 arrivals every 10 steps
        else:
            submit = i  # steady one-per-step arrival
        reqs.append(SimRequest(id=f"{name}-{i}", prompt_len=plen, output_len=olen, submit_step=submit))
    return reqs


# ─── Experiment runner ─────────────────────────────────────────────────────────

@dataclass
class SchedulerRunResult:
    workload: str
    policy: str
    seed: int
    total_pages: int
    block_size: int
    max_batch_size: int
    n_requests: int
    n_completed: int
    n_never_admitted: int
    total_steps: int
    queue_wait_steps: dict = field(default_factory=dict)
    completion_steps: dict = field(default_factory=dict)
    kv_utilization: dict = field(default_factory=dict)
    fairness_jain: float = 0.0
    max_starvation_steps: int = 0


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "mean": float(statistics.mean(values)),
    }


def _jain_fairness(values: list[float]) -> float:
    """Jain's fairness index in (0, 1]; 1.0 == perfectly fair."""
    if not values:
        return 0.0
    s = sum(values)
    sq = sum(v * v for v in values)
    n = len(values)
    return (s * s) / (n * sq) if sq > 0 else 0.0


def run_experiment(
    workload_name: str,
    policy_name: str,
    seed: int = 42,
    total_pages: int = 128,
    block_size: int = 16,
    max_batch_size: int = 16,
    max_steps: int = 100_000,
) -> SchedulerRunResult:
    reqs = build_workload(workload_name, seed)
    kv = KVCacheManager(total_pages=total_pages, block_size=block_size)
    policy = POLICIES[policy_name]()
    sched = Scheduler(kv_manager=kv, policy=policy, max_batch_size=max_batch_size)

    remaining_output = {r.id: r.output_len for r in reqs}
    admit_step: dict[str, int] = {}
    complete_step: dict[str, int] = {}
    by_submit: dict[int, list[SimRequest]] = {}
    for r in reqs:
        by_submit.setdefault(r.submit_step, []).append(r)

    kv_util_samples: list[float] = []
    step = 0
    last_submit = max(r.submit_step for r in reqs)
    while step < max_steps:
        for r in by_submit.get(step, []):
            seq = Sequence(
                id=r.id,
                prompt_tokens=list(range(r.prompt_len)),
                max_tokens=r.output_len,
                sampling_params=SamplingParams(),
                arrival_time=float(step),
            )
            sched.submit(seq)

        batch = sched.step()
        kv_util_samples.append(sched.kv_manager.utilization())

        for seq in batch:
            if seq.id not in admit_step:
                admit_step[seq.id] = step
            if seq.state == SequenceState.PREFILLING:
                seq.mark_decoding()
                continue
            remaining_output[seq.id] -= 1
            seq.append_token(0)
            if remaining_output[seq.id] <= 0:
                seq.mark_finished()
                complete_step[seq.id] = step

        if step >= last_submit and sched.active_batch_size() == 0 and sched.pending_queue_depth() == 0:
            break
        step += 1

    completed = [r.id for r in reqs if r.id in complete_step]
    never_admitted = [r.id for r in reqs if r.id not in admit_step]
    queue_waits = [admit_step[r.id] - r.submit_step for r in reqs if r.id in admit_step]
    completion_spans = [complete_step[i] - admit_step[i] for i in completed]
    fairness = _jain_fairness([1.0 / (1 + w) for w in queue_waits]) if queue_waits else 0.0
    max_starvation = max(queue_waits) if queue_waits else 0

    return SchedulerRunResult(
        workload=workload_name,
        policy=policy_name,
        seed=seed,
        total_pages=total_pages,
        block_size=block_size,
        max_batch_size=max_batch_size,
        n_requests=len(reqs),
        n_completed=len(completed),
        n_never_admitted=len(never_admitted),
        total_steps=step,
        queue_wait_steps=_percentiles([float(w) for w in queue_waits]),
        completion_steps=_percentiles([float(c) for c in completion_spans]),
        kv_utilization={
            "mean": float(statistics.mean(kv_util_samples)) if kv_util_samples else 0.0,
            "max": float(max(kv_util_samples)) if kv_util_samples else 0.0,
        },
        fairness_jain=fairness,
        max_starvation_steps=max_starvation,
    )


def main():
    p = argparse.ArgumentParser(description="Inferna scheduler experiment harness")
    p.add_argument("--workload", choices=list(WORKLOADS), default="mixed")
    p.add_argument("--policy", choices=list(POLICIES), default=None,
                   help="If omitted, runs all policies on the workload.")
    p.add_argument("--all", action="store_true", help="Run every workload x every policy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default=None, help="Optional dir to write JSON summary")
    args = p.parse_args()

    if args.all:
        combos = [(w, pol) for w in WORKLOADS for pol in POLICIES]
    else:
        pols = [args.policy] if args.policy else list(POLICIES)
        combos = [(args.workload, pol) for pol in pols]

    all_results = []
    for wl, pol in combos:
        for rep in range(args.repeats):
            res = run_experiment(wl, pol, seed=args.seed + rep)
            all_results.append(res)
            print(
                f"[{wl:9s} | {pol:8s} | rep{rep}] "
                f"completed={res.n_completed}/{res.n_requests} "
                f"steps={res.total_steps} "
                f"qwait p50/p99={res.queue_wait_steps['p50']:.0f}/{res.queue_wait_steps['p99']:.0f} "
                f"kv_util(mean/max)={res.kv_utilization['mean']:.2f}/{res.kv_utilization['max']:.2f} "
                f"fairness={res.fairness_jain:.3f} starv={res.max_starvation_steps}"
            )

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"scheduler_exp_{int(time.time())}"
        payload = {
            "run_id": run_id,
            "metric_units": "scheduler STEPS (not wall-clock ms); count-based metrics are real",
            "note": "Scheduling-policy behaviour only. Wall-clock TTFT/TPOT come from the GPU load_test harness.",
            "seed": args.seed,
            "repeats": args.repeats,
            "results": [r.__dict__ for r in all_results],
        }
        (out_dir / f"{run_id}.json").write_text(json.dumps(payload, indent=2))
        print(f"\nWrote {out_dir / (run_id + '.json')}")


if __name__ == "__main__":
    main()
