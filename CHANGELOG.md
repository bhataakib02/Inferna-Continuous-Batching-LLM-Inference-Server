# Changelog — Inferna

Format loosely follows [Keep a Changelog](https://keepachangelog.com/). Update this alongside `docs/ROADMAP.md` at the end of each phase, not retroactively — retroactive changelogs tend to lose the "what didn't work" detail that makes this document useful for interview prep later.

## [Unreleased]
### Planned
- Phase 1: MVP single-request serving endpoint.

---

## [core-engineering] - 2026-08-28
### Added
- **True batched inference**: `Engine.prefill` / `Engine.decode_step` now run ONE
  batched model forward pass over N sequences (left padding + explicit
  `position_ids`), replacing the previous per-sequence `for seq: model(seq)` loop.
- **Physical paged KV cache** (`src/kv_cache/paged_cache.py`): real pre-allocated
  K/V blocks + per-sequence block tables; allocate/free/reuse/grow, bounds
  checking, double-free and use-after-free protection.
- **Continuous-batching instrumentation**: `WorkerLoop.step_log` (`StepEvent`)
  records real batch membership + KV utilization per step.
- `benchmarks/scheduler_experiment.py` (FIFO/SJF/fairness across 6 workloads),
  `benchmarks/vllm_compare.py` (CUDA-gated), GPU gate in `benchmarks/load_test.py`.
- Genuine single-adapter PEFT LoRA load/unload; new tests for batched inference,
  paged KV cache, continuous batching, quantization gating, adapter/metrics honesty.
### Changed
- `/metrics` now sources KV utilization + page counts from the real physical
  paged cache; GPU memory is reported only when CUDA is actually present.
- Real benchmark runs are prefixed `real_*` and tagged `"simulated": false`;
  simulated results relabelled SIMULATED / REFERENCE ONLY (numbers unchanged).
- Quantization INT8/INT4 now gated on CUDA + bitsandbytes (`require_quantization_support`).
### Fixed
- LoRA endpoint no longer fakes success — returns 501 without `peft` instead of
  a bogus "loaded" response.
- Removed the hard-coded "half-full" KV fragmentation gauge and its dangling
  Prometheus alert.
### Benchmarked
- **No real GPU numbers were produced.** The dev environment is CPU-only; the
  harness refuses to emit GPU results on CPU. Existing published numbers remain
  SIMULATED. Real GPU benchmarking is pending hardware (see docs/BENCHMARKING.md §9).
### Notes — what didn't work / surprised me
- First batched implementation produced WRONG tokens for short prompts while the
  longest prompt matched. Root cause: GPT-2's absolute position embeddings +
  left padding shift real-token positions. The single-vs-batched correctness gate
  caught it immediately; fixed by passing explicit `position_ids` in both prefill
  and decode. Lesson: a byte-level equivalence test is worth more than eyeballing.
- Stock HF attention needs a contiguous KV tensor, so the paged cache uses a
  contiguous-gather bridge rather than in-kernel PagedAttention. This is a real
  limitation, documented, not papered over.
- `transformers` tries to import TensorFlow and crashes on a protobuf mismatch in
  this env; worked around with `USE_TF=0` set in the engine module.

---

## Template for New Entries
```
## [phase-N] - YYYY-MM-DD
### Added
- ...
### Changed
- ...
### Fixed
- ...
### Benchmarked
- <metric>: <value> (see benchmarks/results/<run_id>/)
### Notes
- Anything that didn't work, was reverted, or surprised you — this is the most valuable section for later interview prep.
```
