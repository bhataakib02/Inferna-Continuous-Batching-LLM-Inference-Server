"""FastAPI application: route definitions for Inferna inference server.

Phase 3: routes now submit requests to the Scheduler and stream tokens
back via SSE. The worker loop (engine/worker.py) runs in a background
thread driving the continuous batching step loop.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from .auth import verify_api_key
from .schemas import GenerateRequest, GenerateResponse
from ..scheduler.request import Sequence, SequenceState, SamplingParams
from ..scheduler.scheduler import Scheduler
from ..scheduler.policy import FIFOPolicy
from ..kv_cache.manager import KVCacheManager
from ..engine.worker import WorkerLoop, TokenEvent
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload engine and start worker loop on server startup if MODEL_PATH is set."""
    if os.environ.get("MODEL_PATH"):
        try:
            get_worker()
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Startup engine initialization deferred: {e}")
    yield
    global _worker
    if _worker is not None:
        _worker.stop()


app = FastAPI(title="Inferna", description="Continuous-Batching LLM Inference Server", lifespan=lifespan)

# ─── Globals ───────────────────────────────────────────────────────────────────
_engine = None
_scheduler: Scheduler | None = None
_worker: WorkerLoop | None = None
_start_time = time.time()


# ─── Engine/Scheduler management ──────────────────────────────────────────────

def get_engine():
    """Returns the inference engine singleton, loading it on first access."""
    global _engine
    if _engine is None:
        from ..engine.engine import InferenceEngine

        model_path = os.environ.get("MODEL_PATH", "")
        if not model_path:
            raise RuntimeError("MODEL_PATH environment variable is required.")
        quantization = os.environ.get("QUANTIZATION", "fp16")
        _engine = InferenceEngine(model_path=model_path, quantization=quantization)  # type: ignore[arg-type]
        _engine.load()
    return _engine


def get_scheduler() -> Scheduler:
    """Returns the scheduler singleton, creating it on first access.

    Phase 4 Step 4A-pre: the scheduler depends on the tensor-free KVCapacityView
    contract. The single physical source of truth is the engine's PagedKVCache.
    If the engine is ALREADY built, its ``paged_cache`` is used directly as the
    capacity view. Otherwise a delegating KVCacheManager (tensor-free counter
    view) is used as a placeholder and ``get_worker`` rebinds the scheduler to
    the engine's physical cache once the engine exists — so there is exactly one
    physical free list in the running server. ``get_scheduler`` does NOT force
    engine construction (that would perturb tests that inject their own engine).
    The scheduler never imports the engine or tensors.
    """
    global _scheduler
    if _scheduler is None:
        block_size = int(os.environ.get("BLOCK_SIZE", "16"))
        total_pages = int(os.environ.get("TOTAL_KV_PAGES", "1024"))
        max_batch_size = int(os.environ.get("MAX_BATCH_SIZE", "32"))
        generation_reserve_blocks = int(os.environ.get("KV_GENERATION_RESERVE_BLOCKS", "0"))

        # Use the physical cache as the capacity view IF the engine is already
        # loaded; otherwise a tensor-free placeholder that get_worker rebinds.
        capacity_view = None
        if _engine is not None and getattr(_engine, "paged_cache", None) is not None:
            capacity_view = _engine.paged_cache
        if capacity_view is None:
            capacity_view = KVCacheManager(total_pages=total_pages, block_size=block_size)

        policy = FIFOPolicy()
        _scheduler = Scheduler(
            capacity=capacity_view,
            policy=policy,
            max_batch_size=max_batch_size,
            generation_reserve_blocks=generation_reserve_blocks,
        )
    return _scheduler


def get_worker() -> WorkerLoop:
    """Returns the worker loop singleton, starting it on first access."""
    global _worker
    if _worker is None:
        engine = get_engine()
        scheduler = get_scheduler()
        # Single physical source of truth: rebind the scheduler's capacity view
        # to the engine's real PagedKVCache (in case the scheduler was created
        # before the engine existed and got a placeholder counter view). There is
        # then exactly ONE physical free list. Tensor-free from the scheduler's
        # perspective: it only sees the KVCapacityView surface.
        if engine.paged_cache is not None:
            scheduler.capacity = engine.paged_cache
            scheduler.kv_manager = engine.paged_cache
        # Ensure physical KV blocks are released when the scheduler evicts a
        # completed/failed sequence.
        scheduler.on_evict = engine.evict_kv_cache
        _worker = WorkerLoop(scheduler=scheduler, engine=engine)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.get_event_loop()
        _worker.start(loop)
    return _worker


@app.on_event("startup")
async def startup_event():
    """Preload engine and start worker loop on server startup if MODEL_PATH is set."""
    if os.environ.get("MODEL_PATH"):
        try:
            get_worker()
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Startup engine initialization deferred: {e}")


def reset_engine() -> None:
    """Resets all singletons — used for testing."""
    global _engine, _scheduler, _worker
    if _worker is not None:
        _worker.stop()
    _engine = None
    _scheduler = None
    _worker = None


def set_engine(engine) -> None:
    """Sets the engine singleton directly — used for testing with mocks."""
    global _engine
    _engine = engine


def set_scheduler(scheduler: Scheduler) -> None:
    """Sets the scheduler singleton directly — used for testing."""
    global _scheduler
    _scheduler = scheduler


def set_worker(worker: WorkerLoop | None) -> None:
    """Sets the worker loop singleton directly — used for testing."""
    global _worker
    _worker = worker


# ─── Routes ────────────────────────────────────────────────────────────────────


@app.get("/health")
async def health() -> dict:
    """Returns {"status": "ok", "model_loaded": bool, "uptime_s": float}."""
    model_loaded = _engine is not None and _engine.is_loaded
    uptime_s = round(time.time() - _start_time, 1)
    return {"status": "ok", "model_loaded": model_loaded, "uptime_s": uptime_s}


@app.post("/generate")
async def generate(req: GenerateRequest, _auth=Depends(verify_api_key)) -> Response:
    """Validates req, submits to Scheduler via the intake queue, and either
    streams SSE events (req.stream=True) or awaits full completion and
    returns a GenerateResponse. Raises HTTPException(400) on invalid params."""
    # Validate against configured limits
    max_output_tokens = int(os.environ.get("MAX_OUTPUT_TOKENS", "2048"))
    max_prompt_tokens = int(os.environ.get("MAX_PROMPT_TOKENS", "4096"))

    if req.max_tokens > max_output_tokens:
        raise HTTPException(
            status_code=400,
            detail=f"max_tokens ({req.max_tokens}) exceeds configured maximum ({max_output_tokens}).",
        )

    # Load/get engine
    try:
        engine = get_engine()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Engine initialization failed: {e}")

    # Validate prompt length
    prompt_tokens = engine.tokenize(req.prompt)
    if len(prompt_tokens) > max_prompt_tokens:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt length ({len(prompt_tokens)} tokens) exceeds configured maximum ({max_prompt_tokens}).",
        )

    # Check queue depth for backpressure
    queue_max_depth = int(os.environ.get("QUEUE_MAX_DEPTH", "256"))
    scheduler = get_scheduler()
    if scheduler.pending_queue_depth() >= queue_max_depth:
        from ..metrics.exporter import record_rejected
        record_rejected()
        raise HTTPException(
            status_code=429,
            detail="Server at capacity. Please retry later.",
        )

    # Create the sequence
    request_id = str(uuid.uuid4())
    sequence = Sequence(
        id=request_id,
        prompt_tokens=prompt_tokens,
        max_tokens=req.max_tokens,
        sampling_params=SamplingParams(
            temperature=req.temperature,
            top_p=req.top_p,
        ),
        arrival_time=time.time(),
    )

    if req.stream:
        return await _handle_streaming(sequence, scheduler, engine)
    else:
        return await _handle_non_streaming(sequence, scheduler, engine)


async def _handle_non_streaming(
    sequence: Sequence, scheduler: Scheduler, engine
) -> GenerateResponse:
    """Handles non-streaming generation: submits to scheduler, waits for completion."""
    start_time = time.perf_counter()

    # For non-streaming in Phase 3, we use the scheduler-driven path
    # by registering a queue and waiting for all tokens
    token_queue: asyncio.Queue[TokenEvent] = asyncio.Queue()
    worker = get_worker()
    worker.register_sequence(sequence.id, token_queue)

    try:
        scheduler.submit(sequence)

        # Wait for all tokens
        generated_text_parts: list[str] = []
        finish_reason = "length"
        ttft_ms: float | None = None

        while True:
            try:
                event = await asyncio.wait_for(token_queue.get(), timeout=120.0)
            except asyncio.TimeoutError:
                finish_reason = "error"
                break

            if ttft_ms is None and event.token_text:
                ttft_ms = (time.perf_counter() - start_time) * 1000.0

            if event.finish_reason:
                finish_reason = event.finish_reason
                if event.token_text:
                    generated_text_parts.append(event.token_text)
                break
            elif event.token_text:
                generated_text_parts.append(event.token_text)

        total_latency_ms = (time.perf_counter() - start_time) * 1000.0
        generated_text = "".join(generated_text_parts)

        return GenerateResponse(
            request_id=sequence.id,
            text=generated_text,
            finish_reason=finish_reason,  # type: ignore[arg-type]
            prompt_tokens=len(sequence.prompt_tokens),
            completion_tokens=len(sequence.generated_tokens),
            ttft_ms=round(ttft_ms or total_latency_ms, 2),
            total_latency_ms=round(total_latency_ms, 2),
        )
    finally:
        # Ensure the sequence is not left active if the client went away or the
        # wait timed out; cancel is idempotent/no-op if already completed.
        scheduler.cancel(sequence.id)
        worker.unregister_sequence(sequence.id)


async def _handle_streaming(
    sequence: Sequence, scheduler: Scheduler, engine
) -> StreamingResponse:
    """Handles streaming generation: submits to scheduler, streams SSE events."""
    token_queue: asyncio.Queue[TokenEvent] = asyncio.Queue()
    worker = get_worker()
    worker.register_sequence(sequence.id, token_queue)
    scheduler.submit(sequence)

    async def event_generator():
        index = 0
        try:
            while True:
                try:
                    event = await asyncio.wait_for(token_queue.get(), timeout=120.0)
                except asyncio.TimeoutError:
                    break

                if event.error:
                    yield f"data: {json.dumps({'error': event.error})}\n\n"
                    break

                if event.finish_reason:
                    if event.token_text:
                        yield f"data: {json.dumps({'token': event.token_text, 'index': index})}\n\n"
                        index += 1
                    yield "data: [DONE]\n\n"
                    break
                elif event.token_text:
                    yield f"data: {json.dumps({'token': event.token_text, 'index': index})}\n\n"
                    index += 1
        finally:
            # Client disconnected or stream ended: cancel the sequence so its
            # physical KV blocks are released promptly rather than lingering
            # until natural completion (Phase 3 Step 4).
            scheduler.cancel(sequence.id)
            worker.unregister_sequence(sequence.id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Request-ID": sequence.id,
        },
    )


@app.get("/metrics")
async def metrics() -> Response:
    """Returns Prometheus-formatted metrics text reflecting REAL runtime state.

    KV utilization and page counts come from the engine's physical paged KV
    cache when the engine is loaded (the actual tensor storage), falling back
    to the scheduler's admission-accounting manager otherwise. GPU memory is
    reported only when CUDA is actually present.
    """
    from ..metrics.exporter import (
        get_metrics_text,
        current_batch_size_gauge_set,
        queue_depth_gauge_set,
        kv_utilization_gauge_set,
        kv_pages_set,
        gpu_memory_gauge_set,
    )

    if _scheduler is not None:
        current_batch_size_gauge_set(_scheduler.active_batch_size())
        queue_depth_gauge_set(_scheduler.pending_queue_depth())

    # Prefer the real physical paged cache for KV metrics.
    from ..kv_cache.paged_cache import PagedKVCache
    paged = _engine.paged_cache if (_engine is not None and _engine.is_loaded) else None
    if isinstance(paged, PagedKVCache):
        allocated = paged.num_blocks - paged.num_free_blocks()
        kv_utilization_gauge_set(paged.utilization())
        kv_pages_set(allocated, paged.num_free_blocks())
    elif _scheduler is not None:
        # Fallback: the scheduler's capacity view. It may be a delegating
        # KVCacheManager (has total_pages/num_free_pages/utilization) or, if the
        # engine loaded but the isinstance check above didn't match, a physical
        # cache. Read defensively via the common capacity surface.
        view = _scheduler.kv_manager
        free = view.free_blocks() if hasattr(view, "free_blocks") else getattr(view, "num_free_pages", lambda: 0)()
        total = getattr(view, "total_pages", None) or getattr(view, "num_blocks", 0)
        allocated = max(0, total - free)
        util = getattr(view, "utilization", lambda: (allocated / total if total else 0.0))()
        kv_utilization_gauge_set(util)
        kv_pages_set(allocated, free)

    # Real GPU memory only when CUDA is genuinely available.
    try:
        import torch
        if torch.cuda.is_available():
            gpu_memory_gauge_set(torch.cuda.memory_allocated() / (1024 * 1024))
    except Exception:
        pass

    metrics_text = get_metrics_text()
    return Response(content=metrics_text, media_type="text/plain; version=0.0.4; charset=utf-8")



# ─── Phase 8: Adapter management ──────────────────────────────────────────────


@app.get("/models")
async def models(_auth=Depends(verify_api_key)) -> dict:
    """Lists the loaded base model, the active LoRA adapter (if any), and
    adapters discoverable on disk (FR-15/FR-16, single-adapter scope)."""
    base_model = os.environ.get("MODEL_PATH", "unknown")
    adapters = []
    adapter_dir = os.environ.get("ADAPTER_DIR", "./adapters")
    if os.path.isdir(adapter_dir):
        adapters = [
            d for d in os.listdir(adapter_dir)
            if os.path.isdir(os.path.join(adapter_dir, d))
        ]
    active = _engine.active_adapter if _engine is not None else None
    return {"base_model": base_model, "adapters": adapters, "active_adapter": active}


@app.post("/adapters/{name}/load")
async def load_adapter(name: str, _auth=Depends(verify_api_key)) -> dict:
    """Load a single LoRA adapter onto the base model via PEFT.

    HONEST SCOPE: this loads and activates ONE adapter for subsequent requests.
    It does NOT implement per-request multi-adapter routing. If PEFT is not
    installed, this returns 501 rather than pretending the adapter loaded.
    """
    adapter_dir = os.environ.get("ADAPTER_DIR", "./adapters")
    adapter_path = os.path.join(adapter_dir, name)

    if not os.path.isdir(adapter_path):
        raise HTTPException(status_code=404, detail=f"Adapter '{name}' not found in {adapter_dir}/")

    engine = get_engine()
    if not engine.peft_available():
        raise HTTPException(
            status_code=501,
            detail="LoRA adapter loading is unavailable: the 'peft' package is not "
                   "installed. Install it (pip install peft) to enable adapters.",
        )
    try:
        load_time_ms = engine.load_adapter(name, adapter_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load adapter '{name}': {e}")

    return {"adapter": name, "active": True, "load_time_ms": round(load_time_ms, 1)}


@app.post("/adapters/unload")
async def unload_adapter(_auth=Depends(verify_api_key)) -> dict:
    """Detach any active LoRA adapter, restoring the base model."""
    engine = get_engine()
    engine.unload_adapter()
    return {"active_adapter": None}
