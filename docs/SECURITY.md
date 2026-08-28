# Security Considerations — Inferna

Scope note: this is a portfolio/demo system, not a hardened multi-tenant production service. This document states the threat model honestly, including what's *not* handled, rather than overclaiming security posture.

## 1. Threat Model
**In scope**: a single-tenant deployment where the operator controls the deployment environment but wants baseline protection against unauthenticated access and accidental data leakage via logs.

**Out of scope** (explicitly, not silently): multi-tenant isolation, prompt-injection defenses at the application layer, rate-limiting per user/tenant (only global backpressure exists), DDoS protection (assumed handled by infrastructure/reverse proxy, not this service).

## 2. Authentication
- Static bearer API key (`API_KEY` env var) required on all endpoints except `/health`.
- **Known limitation**: a single shared key, not per-client keys with revocation — acceptable for a portfolio demo, explicitly called out as a production gap (multi-key/OAuth would be the natural extension).

## 3. Data Handling
- Prompts and responses are **not logged** at default verbosity (NFR-8) — only lengths and timestamps.
- Model weights are mounted read-only in deployment (`architecture.md §9`) to prevent tampering.
- No prompt/response data is persisted beyond the lifetime of a request unless `VERBOSE_LOGGING=true` is explicitly set (dev-only).

## 4. Input Validation
- Prompt length capped (`MAX_PROMPT_TOKENS`) to prevent trivially resource-exhausting requests.
- `max_tokens` capped (`MAX_OUTPUT_TOKENS`) for the same reason.
- Malformed JSON / missing required fields rejected at the API layer (HTTP 400) before reaching the Scheduler — the Scheduler and Engine never see unvalidated input.

## 5. Resource Exhaustion / DoS Considerations
- `QUEUE_MAX_DEPTH` bounds the pending queue; beyond it, new requests are rejected (HTTP 429) rather than queued unboundedly, preventing memory exhaustion via an unbounded backlog.
- KV-cache backpressure (`design.md §2.3`) prevents GPU OOM from over-admission — this is a reliability property that also happens to be a security-relevant one (a naive implementation without backpressure would be trivially exhaustible by a burst of large requests).

## 6. Dependency Security
- `requirements.txt`/`pyproject.toml` pinned versions; recommend running `pip-audit` or `safety` in CI (documented as a TODO if not yet wired into the pipeline in `docs/TESTING.md §6`).
- Base Docker image pinned to a specific CUDA/PyTorch tag, not `latest`, for reproducibility and to avoid unexpected upstream changes.

## 7. What This Project Deliberately Does Not Claim
- Not resistant to a malicious operator with container/host access (no secrets management beyond env vars — a real deployment would use a secrets manager).
- Not resistant to adversarial prompts designed to extract training data or jailbreak the underlying model — that's a model-alignment concern, out of scope for a serving-infrastructure project, and worth being able to say clearly in an interview rather than conflating the two.

## 8. Recommended Production Hardening (future work, not built)
- Per-client API keys with rotation/revocation.
- Rate limiting per client, not just global queue depth.
- TLS termination (assumed handled by a reverse proxy/load balancer in front of this service, not implemented in-app).
- Structured secrets management (e.g., a vault) instead of plain `.env` files.
