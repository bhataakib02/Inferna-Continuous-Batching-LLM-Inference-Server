# Demo Strategy — Inferna

Purpose: a script for showing this project to a recruiter/interviewer in under 5 minutes, and a longer version for a technical deep-dive.

## 1. The 90-Second Version (non-technical or time-constrained audience)
1. **One sentence**: "I built the core piece of infrastructure that makes serving LLMs at scale affordable — a batching engine that improved throughput by [X]x over naive serving."
2. **Show the Grafana dashboard** live or via the recorded video (`docs/MONITORING.md §5`) — batch size fluctuating, GPU utilization pinned high, latency staying low under load. Visual, immediately legible.
3. **One number**: throughput or cost-per-token improvement, with the baseline stated inline.

## 2. The 5-Minute Version (technical screener)
1. Problem statement: naive LLM serving wastes GPU capacity — static batches idle while waiting for the slowest sequence, and memory is either over-allocated (wasteful) or fragmented (crashes).
2. Show the architecture diagram (`architecture.md §3`) — walk through one request's lifecycle in 30 seconds.
3. Show the KV-cache paging idea with the diagram in `design.md §1` — this is the single most "aha" concept, worth the extra 30 seconds to explain the page table analogy to OS virtual memory.
4. Show the benchmark comparison table (README) — baseline vs. continuous batching vs. vLLM, with the honest gap explanation.
5. Close with the Phase 9 research finding — whatever the scheduling-policy experiment showed, positive or negative — since it signals you went past "made it work" into "measured whether my hypothesis was right."

## 3. The Deep-Dive Version (onsite/technical interview)
Be ready to:
- Whiteboard the component diagram from memory (`architecture.md §3`), including which component owns what state.
- Walk through the scheduler step loop pseudocode (`design.md §2.2`) and explain the backpressure behavior.
- Explain at least one bug you hit and fixed (per `docs/DECISIONS.md`'s spirit — have a real debugging story ready, not a sanitized one).
- Defend the FIFO-default decision (ADR-004) and describe what your Phase 9 experiment tested and found.
- Answer "how do you know it's correct?" with specific unit tests (`docs/TESTING.md`), not "I tested it."

## 4. Live Demo Setup Checklist
- [ ] Server running and warmed up (first request after cold-start is slower — don't let that be the first thing shown).
- [ ] Grafana dashboard open in a second window/tab, pre-filtered to the last 15 minutes.
- [ ] A prepared `curl`/client script ready to fire a burst of concurrent requests on command (don't type this live under time pressure).
- [ ] A fallback: the recorded demo video, in case live GPU access isn't available at demo time (e.g., interview is remote and you don't want to pay for an always-on GPU instance).

## 5. What NOT to Do in a Demo
- Don't lead with the architecture diagram before stating the problem — context first, diagram second.
- Don't show a single latency number without stating what it's relative to.
- Don't claim to have "beaten vLLM" unless the benchmark genuinely shows that under a fair comparison (`docs/BENCHMARKING.md §7`) — an honest, well-explained gap is a *better* interview story than an implausible claim of beating a heavily-optimized production system.

## 6. Assets to Prepare in Advance
| Asset | Where it comes from |
|---|---|
| Recorded dashboard video | `docs/MONITORING.md §5` |
| Architecture diagram (clean, exportable) | `architecture.md §3`, redrawn cleanly for slides if needed |
| Benchmark results table | `docs/BENCHMARKING.md`, `benchmarks/results/` |
| One debugging story, written down | Personal notes during Phase 3 development |
| 2-minute verbal walkthrough, rehearsed | This document, §2 |


## 7. Prepared Assets

Ready-to-use assets for demo and interview scenarios:

| Asset | Location | Notes |
|---|---|---|
| Burst demo (PowerShell) | `scripts/development/demo_burst.ps1` | Fires 20 concurrent requests, reports per-request latency and summary stats |
| Burst demo (Bash/Linux) | `scripts/development/demo_burst.sh` | Same as above, for Linux/macOS/WSL environments |
| Benchmark results | `benchmarks/results/` | Full benchmark data (throughput, latency percentiles, GPU memory) |
| README results table | `README.md` | Summary comparison table filled from benchmark data |

**Note:** Grafana dashboard recording requires a live GPU instance with the server running under load. Record during a benchmark run or use the burst script to generate visible traffic.
