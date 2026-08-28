"""Worker loop — the continuous batching execution engine.

Runs in a dedicated thread, driving the Scheduler.step() → Engine.prefill /
decode_step cycle. The async API layer communicates with this loop via
thread-safe queues (requests in, token events out).

This is the core of continuous batching: there is no fixed "batch complete"
barrier. Sequences join and leave the active batch at arbitrary token steps,
and every decode step runs ONE batched model forward pass over all currently
active sequences (see engine.decode_step).

Instrumentation
---------------
The worker records a StepEvent per executed step capturing actual batch
membership (prefill + decode ids) and KV utilization. This is real runtime
data used by the continuous-batching test and monitoring — it is NOT a
hard-coded example log.
"""

from __future__ import annotations

import asyncio
import threading
import time
import logging
from collections import deque
from dataclasses import dataclass, field

from ..scheduler.scheduler import Scheduler
from ..scheduler.request import Sequence, SequenceState
from ..engine.engine import InferenceEngine

logger = logging.getLogger(__name__)


@dataclass
class TokenEvent:
    """Pushed to the API layer when a token is generated or a sequence ends."""
    sequence_id: str
    token_id: int | None = None
    token_text: str = ""
    finish_reason: str | None = None
    error: str | None = None


@dataclass
class StepEvent:
    """Runtime record of one worker step's batch membership (instrumentation)."""
    step: int
    prefill_ids: list[str] = field(default_factory=list)
    decode_ids: list[str] = field(default_factory=list)
    active_ids: list[str] = field(default_factory=list)
    kv_utilization: float = 0.0


class WorkerLoop:
    """Drives the continuous batching step loop in a background thread."""

    def __init__(self, scheduler: Scheduler, engine: InferenceEngine) -> None:
        self.scheduler = scheduler
        self.engine = engine
        self._running = False
        self._thread: threading.Thread | None = None
        self._token_queues: dict[str, asyncio.Queue] = {}
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._step_interval = 0.001  # 1ms polling when idle
        self._step_count = 0
        # Bounded ring buffer of recent StepEvents for instrumentation/tests.
        self.step_log: deque[StepEvent] = deque(maxlen=10000)
        self._instrument = True

    # ── Queue registration ─────────────────────────────────────────────────────

    def register_sequence(self, sequence_id: str, queue: asyncio.Queue) -> None:
        self._token_queues[sequence_id] = queue

    def unregister_sequence(self, sequence_id: str) -> None:
        self._token_queues.pop(sequence_id, None)

    # ── Thread lifecycle ────────────────────────────────────────────────────────

    def start(self, event_loop: asyncio.AbstractEventLoop) -> None:
        if self._running:
            return
        self._running = True
        self._event_loop = event_loop
        self._thread = threading.Thread(target=self._run, daemon=True, name="inferna-worker")
        self._thread.start()
        logger.info("Worker loop started")

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("Worker loop stopped")

    @property
    def is_running(self) -> bool:
        return self._running

    def _run(self) -> None:
        while self._running:
            try:
                self._step()
            except Exception as e:
                logger.error(f"Worker loop error: {e}", exc_info=True)
                time.sleep(0.01)

    # ── One scheduling + inference step ─────────────────────────────────────────

    def step_once(self) -> StepEvent | None:
        """Public single-step entry point (used by tests to drive the loop
        deterministically without the background thread). Returns the StepEvent
        for the executed step, or None if there was nothing to do."""
        return self._step()

    def _step(self) -> StepEvent | None:
        batch = self.scheduler.step()
        if not batch:
            time.sleep(self._step_interval)
            return None

        self._step_count += 1
        to_prefill = [s for s in batch if s.state == SequenceState.PREFILLING]
        to_decode = [s for s in batch if s.state == SequenceState.DECODING]

        # ── Prefill newly admitted sequences (one batched forward) ──────────
        if to_prefill:
            try:
                # Ensure physical KV blocks exist for each new sequence.
                for seq in to_prefill:
                    if self.engine.paged_cache is not None and not self.engine.paged_cache.has_sequence(seq.id):
                        self.engine.paged_cache.allocate(seq.id, 0)
                self.engine.prefill(to_prefill)
                for seq in to_prefill:
                    seq.mark_decoding()
                    if seq.first_token_time is None:
                        seq.first_token_time = time.time()
            except Exception as e:
                logger.error(f"Prefill error: {e}", exc_info=True)
                for seq in to_prefill:
                    seq.mark_failed()
                    self.engine.evict_kv_cache(seq.id)
                    self._emit_event(TokenEvent(sequence_id=seq.id, finish_reason="error", error=str(e)))

        # ── Decode one step for all in-progress sequences (one batched forward) ──
        if to_decode:
            try:
                next_tokens = self.engine.decode_step(to_decode)
                for seq in to_decode:
                    token_id = next_tokens.get(seq.id)
                    if token_id is None:
                        continue
                    if seq.first_token_time is None:
                        seq.first_token_time = time.time()

                    eos_id = self.engine.tokenizer.eos_token_id if self.engine.tokenizer else None
                    if token_id == eos_id:
                        seq.mark_finished()
                        self._emit_event(TokenEvent(sequence_id=seq.id, finish_reason="eos"))
                        continue

                    seq.append_token(token_id)
                    if seq.reached_max_tokens():
                        seq.mark_finished()
                        self._emit_event(TokenEvent(
                            sequence_id=seq.id, token_id=token_id,
                            token_text=self.engine.decode_tokens([token_id]),
                            finish_reason="length",
                        ))
                    else:
                        self._emit_event(TokenEvent(
                            sequence_id=seq.id, token_id=token_id,
                            token_text=self.engine.decode_tokens([token_id]),
                        ))
            except Exception as e:
                logger.error(f"Decode step error: {e}", exc_info=True)
                for seq in to_decode:
                    seq.mark_failed()
                    self.engine.evict_kv_cache(seq.id)
                    self._emit_event(TokenEvent(sequence_id=seq.id, finish_reason="error", error=str(e)))

        evt = StepEvent(
            step=self._step_count,
            prefill_ids=[s.id for s in to_prefill],
            decode_ids=[s.id for s in to_decode],
            active_ids=[s.id for s in batch],
            kv_utilization=(
                self.engine.paged_cache.utilization()
                if self.engine.paged_cache is not None else 0.0
            ),
        )
        if self._instrument:
            self.step_log.append(evt)
        return evt

    def _emit_event(self, event: TokenEvent) -> None:
        queue = self._token_queues.get(event.sequence_id)
        if queue is None:
            return
        if self._event_loop is not None and not self._event_loop.is_closed():
            self._event_loop.call_soon_threadsafe(queue.put_nowait, event)
