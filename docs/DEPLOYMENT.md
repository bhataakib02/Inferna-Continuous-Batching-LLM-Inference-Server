# Deployment Guide — Inferna

## 1. Local Development (no Docker)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # edit MODEL_PATH etc, see docs/CONFIGURATION.md
uvicorn src.api.app:app --reload --port 8000
```
Requires a CUDA-capable GPU with drivers matching the PyTorch build in `requirements.txt`. Falls back to CPU only for smoke-testing the API layer (generation will be too slow to benchmark meaningfully on CPU).

## 2. Docker (single container, dev)
```bash
docker build -t inferna:dev -f deploy/docker/Dockerfile .
docker run --gpus all -p 8000:8000 --env-file .env inferna:dev
```

## 3. Full Stack (server + monitoring) via Docker Compose
```bash
docker compose up
```
Brings up:
| Service | Port | Purpose |
|---|---|---|
| `inferna-server` | 8000 | The inference API |
| `prometheus` | 9090 | Scrapes `inferna-server:8000/metrics` every 5s |
| `grafana` | 3000 | Pre-provisioned dashboard, see `docs/MONITORING.md` |

`docker-compose.yml` mounts model weights as a read-only volume rather than baking them into the image (see `architecture.md §6.2` — keeps image builds fast and avoids re-pushing multi-GB images on every code change).

## 4. Cloud GPU Deployment (RunPod / Lambda Labs / similar)
1. Provision a GPU instance with sufficient VRAM for the target model (see `docs/CONFIGURATION.md` for sizing guidance).
2. Install Docker + NVIDIA Container Toolkit if not preinstalled.
3. `git clone` the repo, set `.env` with production values (**a real `API_KEY`, not the dev default**).
4. `docker compose up -d`.
5. Verify: `curl http://<instance-ip>:8000/health`.
6. Point `benchmarks/load_test.py --server_url` at the instance for remote benchmarking.

Record the instance type, hourly cost, and cold-start time in `benchmarks/results/<run_id>/env.json` (per `docs/BENCHMARKING.md §2`) — cost-per-token calculations depend on this.

## 5. Cold-Start Time (NFR-12)
Measured as: container start timestamp → first successful `/health` returning `model_loaded: true`. Dominated by model weight loading; quantized models load faster (smaller files) — report both FP16 and quantized cold-start times.

## 6. Rolling Updates / Restarts
v1 has no zero-downtime deployment mechanism (single instance, single GPU — documented limitation, not an oversight). A restart drops in-flight requests; clients should implement retry logic. This is explicitly out of scope per `architecture.md §10` and would be addressed by the horizontal-scaling extension described in `architecture.md §7`.

## 7. Rollback
Docker images are tagged by git commit hash. Rollback = `docker compose down && docker run <previous-tag>`. No automated rollback pipeline in v1 — manual, documented process only.

## 8. Environment Parity Checklist (dev → prod)
- [ ] Same CUDA/driver version where possible (mismatches are the most common source of "works locally, fails in prod" for GPU workloads).
- [ ] `AUTH_DISABLED=false` in every non-local environment.
- [ ] `VERBOSE_LOGGING=false` in every non-local environment (privacy — NFR-8).
- [ ] Resource limits (`MAX_BATCH_SIZE`, `TOTAL_KV_PAGES`) tuned for the actual deployed GPU's VRAM, not left at defaults tuned for a dev machine.
