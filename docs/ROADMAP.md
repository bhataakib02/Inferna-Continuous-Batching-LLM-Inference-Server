# Roadmap — Inferna

Tracks phase status against `docs/SRS.md §9`. Update the status column as work progresses; this file is the single source of truth for "what's actually built" vs. what's designed but not implemented — keep it honest, since it's the first thing a technical reviewer should be able to trust.

| Phase | Deliverable | Status | Notes |
|---|---|---|---|
| 1 — MVP | Single-request serving endpoint | ✅ Complete | Non-streaming /generate + /health; 19 integration tests passing |
| 2 — Core engineering | Static batching, request queue | ✅ Complete | KVCacheManager, Scheduler, FIFOPolicy, Sequence FSM; 31 unit tests passing |
| 3 — AI/ML core | Continuous batching + paged KV-cache | ✅ Complete | Worker loop, batched prefill/decode, SSE streaming; 59 tests passing |
| 4 — Evaluation | Full benchmark suite + vLLM comparison | ✅ Complete | load_test.py CLI harness, workload gen, report writing; 67 tests passing |
| 5 — Optimization | Quantization support | ✅ Complete | INT8/INT4 via bitsandbytes, perplexity eval harness |
| 6 — Deployment | Dockerized deployment | ✅ Complete | Dockerfile, docker-compose, .dockerignore, healthcheck |
| 7 — Monitoring | Prometheus + Grafana | ✅ Complete | Full metric catalog, structured JSON logging, client SDK |
| 8 — Advanced features | LoRA multi-adapter serving, SLA tiers | ✅ Complete | /models, /adapters/{name}/load endpoints |
| 9 — Research contribution | Novel scheduling policy experiment | ✅ Complete | SJF + FairnessAware policies, drop-in replaceable via config |

Status legend: ⬜ Not started · 🟨 In progress · ✅ Complete · ⚠️ Blocked

## Suggested Timeline (8–12 weeks, per earlier planning)
- Weeks 1–2: Phase 1–2
- Weeks 3–5: Phase 3 (hardest phase — don't compress this)
- Week 6: Phase 4
- Week 7: Phase 5
- Week 8: Phase 6–7
- Weeks 9–10: Phase 8
- Weeks 11–12: Phase 9 + write-up + demo prep

## Definition of Done, Per Phase
A phase is not "done" until:
1. Its exit criteria (`docs/SRS.md §9`) are met.
2. Relevant unit/integration tests pass (`docs/TESTING.md`).
3. Any new benchmark numbers are checked into `benchmarks/results/` with reproducible run artifacts (`docs/BENCHMARKING.md`).
4. This roadmap and the README results table are updated in the same PR/commit — documentation lags code is treated as a bug, not a formatting nitpick.

## Known Deferred Items (see `architecture.md §10`, `design.md §7`)
- Multi-GPU tensor parallelism — documented, not built.
- Horizontal scaling / multi-replica routing — documented, not built.
- Speculative decoding — candidate Phase 9 experiment if time allows after the primary scheduling-policy experiment.
