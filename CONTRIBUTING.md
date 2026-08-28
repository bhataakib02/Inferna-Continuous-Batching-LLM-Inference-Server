# Contributing — Inferna

This is a solo portfolio project, but following a real contribution workflow (even working alone) produces the commit history and process evidence that `docs/RESUME.md` and interview conversations depend on — see the earlier project-review note on what makes a project look genuinely self-engineered versus AI-generated.

## Workflow
1. Create a branch per feature/phase: `git checkout -b phase-3-continuous-batching`.
2. Commit in small, logical increments — each commit should represent one coherent step (e.g., "add page table data structure," then separately "add allocation/free logic," then "add unit tests for page table"), not one giant commit per phase.
3. Write the failing test before the fix where practical (even loosely TDD-style) — this naturally produces the kind of commit history that demonstrates real debugging, not just finished code appearing fully formed.
4. Open a PR against `main` even when working solo — use the PR description to record what you tried, what didn't work, and why you made the design choice you made. This becomes primary source material for `docs/DECISIONS.md` and interview stories.
5. Update `docs/ROADMAP.md`'s status column and any affected docs in the same PR as the code change.

## Commit Message Convention
```
<type>(<scope>): <short summary>

<optional body: what and why, not just what>
```
Types: `feat`, `fix`, `test`, `docs`, `perf`, `refactor`, `chore`.

Example:
```
feat(kv_cache): implement paged allocator with free-list

Replaces the earlier fixed-length-per-sequence allocation with a
page-based free-list allocator per design.md §1. Fixes the memory
waste observed in the Phase 2 baseline where short sequences still
reserved max-length KV tensors.
```

## Code Style
- Python: `ruff` for linting, `black` for formatting, `mypy` for type checking — all run in CI (`docs/TESTING.md §6`).
- New public functions/classes require a docstring matching the signature style already used in `docs/functions.md`.

## Before Opening a PR
- [ ] `pytest tests/unit tests/integration` passes.
- [ ] `ruff check .` and `mypy src/` pass.
- [ ] Any new/changed behavior is reflected in the relevant `docs/*.md`.
- [ ] Any new benchmark claim has a corresponding `benchmarks/results/<run_id>/` artifact.

## Adding a New Scheduling Policy (common extension point)
1. Implement the `SchedulingPolicy` protocol in `scheduler/policy.py` (`functions.md §3`).
2. Add unit tests mirroring `test_policy.py`'s coverage of `FIFOPolicy`.
3. Run the standard benchmark workload against it per `docs/BENCHMARKING.md`.
4. Add an ADR entry (`docs/DECISIONS.md`) documenting the motivation and result, even if the result is negative.
