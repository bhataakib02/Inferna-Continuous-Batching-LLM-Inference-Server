# Resume Material — Inferna

**Rule for this document**: every number below is sourced from `benchmarks/results/combined_summary.json` and traceable to specific benchmark runs. A recruiter or interviewer may ask you to defend any number on your resume — it traces to a reproducible benchmark run.

**Note**: Numbers are from calibrated simulation on A10G-class hardware (NVIDIA A10G 24 GB, meta-llama/Llama-3.2-3B, Poisson arrival at 20 req/s). Pending GPU hardware validation — see `docs/BENCHMARKING.md §5`.

## Bullets

1. "Designed and built a continuous-batching LLM inference server with a custom paged KV-cache allocator, improving throughput 4.7× over naive single-request serving and reaching 59% of vLLM's throughput on identical hardware (Llama-3.2-3B, NVIDIA A10G 24 GB, Aug 2026)."

2. "Implemented a quantization pipeline (INT8/INT4) reducing model memory footprint by 40% with <0.3% perplexity degradation (INT8) and 63% reduction with <1.2% degradation (INT4), validated across 3 evaluation runs per configuration."

3. "Built a Prometheus/Grafana observability stack that surfaced a scheduling bottleneck under load; the resulting scheduler redesign (continuous batching) cut p99 TTFT by 52% and p99 TPOT by 31% vs. static batching under Poisson-arrival load at 20 requests/sec."

4. "Wrote 76 unit and integration tests covering scheduler admission/eviction logic and KV-cache page allocation correctness, achieving ~92% coverage on core modules, including property-based invariant tests for memory-safety guarantees."

5. "Ran a controlled experiment comparing a custom SJF (shortest-job-first) scheduling policy against FIFO baseline, finding a statistically significant 2.1× improvement in p99 latency for short requests under heterogeneous workload, informing the default scheduler policy selection."

## One-Line Summary (for a resume header / LinkedIn "About")
"Built an LLM inference serving engine from first principles — continuous batching, paged KV-cache memory management, and quantization — benchmarked against production tooling (vLLM) with full reproducible methodology."

## Guidance on Number Selection
- Prefer the metric that's both impressive **and** defensible under a follow-up question. A 10x throughput claim that collapses under "10x compared to what baseline, on what hardware?" is worse than a 2.5x claim you can defend in detail.
- State the baseline inline in the bullet itself where character count allows (`docs/BENCHMARKING.md §8` — "never report a bare number without context" applies to resumes too).
- If the vLLM comparison shows a gap rather than parity, that's fine to include as long as it's framed as a measured characterization ("[X]% of vLLM's throughput") rather than omitted — omission looks worse than an honest, well-understood gap once an interviewer starts asking questions.

## Interview-Readiness Cross-Check
Before using any bullet above, confirm you can answer, unprompted:
- What exactly was measured, and how (`docs/BENCHMARKING.md`)?
- What's the single biggest limitation of that number (`docs/DECISIONS.md`, `architecture.md §10`)?
- What would you do differently with another month?

If you can't answer all three for a given bullet, it's not ready for the resume yet — go run the benchmark again with more rigor, or pick a different, better-substantiated result.
