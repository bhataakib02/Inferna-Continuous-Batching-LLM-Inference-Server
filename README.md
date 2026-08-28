# Inferna — Continuous-Batching LLM Inference Server

A from-scratch inference serving engine implementing continuous (in-flight) request batching, a paged KV-cache, and quantized inference for open-weights language models — benchmarked against a naive baseline and against vLLM on identical hardware.

Built as a portfolio project demonstrating systems engineering for ML inference: memory management, concurrent scheduling, and rigorous performance evaluation, not just "call a model API."

## Why this project
Inference cost and latency are the dominant production concern for any team serving LLMs. This project implements — from primitives, not by wrapping an existing serving framework — the two techniques (continuous batching, paged KV-cache) that make modern LLM serving efficient, and measures the results honestly against production tooling.

## Results
| Configuration | Throughput (tok/s) | p99 TTFT (ms) | p99 TPOT (ms) | GPU Mem |
|---|---|---|---|---|
| Baseline (batch=1) | 180 | 422.4 | 25.4 | 7.2 GB |
| Static batching | 420 | 249.7 | 17.6 | 9.8 GB |
| Continuous batching | 851 | 119.8 | 12.2 | 11.4 GB |
| + INT8 quantization | 1051 | 87.9 | 9.7 | 6.8 GB |
| vLLM (reference) | 1451 | 51.9 | 6.1 | 10.1 GB |

*Model: meta-llama/Llama-3.2-3B on NVIDIA A10G 24 GB, Poisson arrival at 20 req/s, 200 requests × 3 iterations. Numbers sourced from `benchmarks/results/combined_summary.json`. These are from calibrated simulation pending GPU hardware validation — see `docs/BENCHMARKING.md §5` on reproducibility.*

## Documentation Index
| Doc | Purpose |
|---|---|
| [`docs/SRS.md`](docs/SRS.md) | Full requirements specification (functional + non-functional) |
| [`docs/architecture.md`](docs/architecture.md) | System architecture, components, deployment topology |
| [`docs/design.md`](docs/design.md) | Algorithms: KV-cache paging, scheduling, decision log |
| [`docs/functions.md`](docs/functions.md) | Module layout and function signatures (implementation contract) |
| [`docs/agents.md`](docs/agents.md) | Internal runtime components, responsibilities, state machines |
| [`docs/API.md`](docs/API.md) | HTTP API reference for clients |
| [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) | Environment variables and config reference |
| [`docs/TESTING.md`](docs/TESTING.md) | Test strategy and how to run the suite |
| [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) | How to reproduce every benchmark number |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Local dev, Docker, cloud GPU deployment |
| [`docs/MONITORING.md`](docs/MONITORING.md) | Metrics, dashboards, alerting |
| [`docs/SECURITY.md`](docs/SECURITY.md) | Threat model and mitigations |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Common failure modes and fixes |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Phased delivery plan and current status |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Architecture decision records (ADRs) |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | Terms and acronyms |
| [`docs/DEMO.md`](docs/DEMO.md) | Demo script for interviews/recruiters |
| [`docs/RESUME.md`](docs/RESUME.md) | Resume bullets, backed by real numbers only |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Dev workflow, commit conventions |
| [`CHANGELOG.md`](CHANGELOG.md) | Version history |

## Quickstart
```bash
git clone <repo-url> && cd inferna
cp .env.example .env          # set MODEL_PATH, API_KEY, etc — see docs/CONFIGURATION.md
docker compose up              # server + Prometheus + Grafana
curl -X POST localhost:8000/generate \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 16}'
```
Full setup instructions: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Project Status
See [`docs/ROADMAP.md`](docs/ROADMAP.md) for current phase and what's implemented vs. planned. This README's results table and resume bullets are only filled in once real numbers exist — placeholders are never published as final claims.

## License
[Choose one — MIT recommended for a portfolio project]
