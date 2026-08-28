# Configuration Reference — Inferna

All configuration is via environment variables (12-factor style), documented here and mirrored in `.env.example`. No config lives in code.

## Model & Engine
| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | *(required)* | Hugging Face model ID or local path to base model weights |
| `QUANTIZATION` | `fp16` | One of `fp16`, `int8`, `int4` |
| `MAX_PROMPT_TOKENS` | `4096` | Hard cap on input prompt length |
| `MAX_OUTPUT_TOKENS` | `2048` | Hard cap on `max_tokens` per request |
| `BLOCK_SIZE` | `16` | KV-cache page size, in tokens (see `design.md §1`) |
| `TOTAL_KV_PAGES` | auto-computed from available VRAM | Override only for testing memory-pressure behavior |

## Scheduler
| Variable | Default | Description |
|---|---|---|
| `MAX_BATCH_SIZE` | `32` | Max concurrent sequences in the active batch |
| `SCHEDULING_POLICY` | `fifo` | Pluggable per `design.md §2.4`; `fifo` or a registered Phase 9 policy name |
| `QUEUE_MAX_DEPTH` | `256` | Requests beyond this are rejected with HTTP 429 rather than queued indefinitely |

## API / Auth
| Variable | Default | Description |
|---|---|---|
| `API_KEY` | *(required in prod)* | Bearer token clients must supply |
| `AUTH_DISABLED` | `false` | Dev-only bypass; must never be `true` outside local development |
| `PORT` | `8000` | HTTP listen port |

## Logging & Metrics
| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `info` | `debug`, `info`, `warning`, `error` |
| `VERBOSE_LOGGING` | `false` | If `true`, logs full prompt/response text — opt-in only (NFR-8) |
| `METRICS_PORT` | same as `PORT` | `/metrics` served on the main port by default; can be split off |

## Adapters (Phase 8)
| Variable | Default | Description |
|---|---|---|
| `ADAPTER_DIR` | `./adapters` | Directory scanned for loadable LoRA adapters |

## Example `.env`
```
MODEL_PATH=meta-llama/Llama-3.2-3B
QUANTIZATION=fp16
MAX_BATCH_SIZE=32
API_KEY=change-me-before-deploying
LOG_LEVEL=info
```

## Precedence
Environment variables > `.env` file > hardcoded defaults in `config.py`. No config value should ever require a code change to adjust — if you find yourself editing a `.py` file to change a limit, that's a bug against this spec.
