"""Worker loop — the continuous batching execution engine.

Runs in a dedicated thread, driving the Scheduler.step() → Engine.prefill/decode_step
cycle per architecture.md §5. The async API layer communicates with this loop via
thread-safe queues (requests in, token events out).

This is the core of continuous batching: there's no fixed "batch complete" barrier.
Sequences join and leave the active batch at arbitrary token steps.
"""

from __future__ import annotations

import asyncio
import threading
import time
import logging
from dataclasses import dataclass, field
from typing import Any

from ..scheduler.scheduler import Scheduler
from ..scheduler.request import Sequence, SequenceState
from ..engine.engine import InferenceEngine

logger = logging.getLogger(__name__)


@dataclass
class TokenEvent:
    """An event pushed to the API layer when a token is generated or sequence completes."""
    sequence_id: str
    token_id: int | None = None  # None means sequence is complete
    token_text: str = ""
    finish_reason: str | None = None  # "eos", "length", "error"
    error: str | None = None


class WorkerLoop:
    """Drives the continuous batching step loop in a background thread.

    Communication:
    - Requests come in via Scheduler.submit() (thread-safe).
    - Token events are dispatched to per-sequence asyncio.Queue instances
      registered by the API layer.
    """

    def __init__(self, scheduler: Scheduler, engine: InferenceEngine) -> None:
        self.scheduler = scheduler
        self.engine = engine
        self._running = False
        self._thread: threading.Thread | None = None
        self._token_queues: dict[str, asyncio.Queue] = {}
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._step_interval = 0.001  # 1ms polling when idle

    def register_sequence(self, sequence_id: str, queue: asyncio.Queue) -> None:
        """Registers an asyncio Queue for receiving token events for a sequence.

        Called by the API layer before submitting the sequence to the scheduler.
        """
        self._token_queues[sequence_id] = queue

    def unregister_sequence(self, sequence_id: str) -> None:
        """Removes the token queue registration for a sequence."""
        self._token_queues.pop(sequence_id, None)

    def start(self, event_loop: asyncio.AbstractEventLoop) -> None:
        """Starts the worker loop in a background thread."""
        if self._running:
            return
        self._running = True
        self._event_loop = event_loop
        self._thread = threading.Thread(target=self._run, daemon=True, name="inferna-worker")
        self._thread.start()
        logger.info("Worker loop started")

    def stop(self) -> None:
        """Signals the worker loop to stop and waits for the thread to exit."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("Worker loop stopped")

    @property
    def is_running(self) -> bool:
        return self._running

    def _run(self) -> None:
        """The main step loop executed in the worker thread."""
        while self._running:
            try:
                self._step()
            except Exception as e:
                logger.error(f"Worker loop error: {e}", exc_info=True)
                # Don't crash the loop — log and continue
                time.sleep(0.01)

    def _step(self) -> None:
        """Execute one scheduling + inference step."""
        # Get the active batch from the scheduler
        batch = self.scheduler.step()

        if not batch:
            # Nothing to do — sleep briefly to avoid busy-spinning
            time.sleep(self._step_interval)
            return

        # Separate newly admitted (PREFILLING) from in-progress (DECODING) sequences
        to_prefill = [seq for seq in batch if seq.state == SequenceState.PREFILLING]
        to_decode = [seq for seq in batch if seq.state == SequenceState.DECODING]

        # Prefill newly admitted sequences
        if to_prefill:
            try:
                self.engine.prefill(to_prefill)
                for seq in to_prefill:
                    seq.mark_decoding()
                    # Record first-token time (prefill complete = first token imminent)
                    if seq.first_token_time is None:
                        seq.first_token_time = time.time()
            except Exception as e:
                logger.error(f"Prefill error: {e}", exc_info=True)
                for seq in to_prefill:
                    seq.mark_failed()
                    self._emit_event(TokenEvent(
                        sequence_id=seq.id,
                        finish_reason="error",
                        error=str(e),
                    ))

        # Decode one step for all in-progress sequences
        if to_decode:
            try:
                next_tokens = self.engine.decode_step(to_decode)
                for seq in to_decode:
                    token_id = next_tokens.get(seq.id)
                    if token_id is None:
                        continue

                    # Record first-token time if not set
                    if seq.first_token_time is None:
                        seq.first_token_time = time.time()

                    # Check for EOS
                    eos_id = self.engine.tokenizer.eos_token_id if self.engine.tokenizer else None
                    if token_id == eos_id:
                        seq.mark_finished()
                        self._emit_event(TokenEvent(
                            sequence_id=seq.id,
                            finish_reason="eos",
                        ))
                        continue

                    # Append token
                    seq.append_token(token_id)

                    # Check max_tokens
                    if seq.reached_max_tokens():
                        seq.mark_finished()
                        self._emit_event(TokenEvent(
                            sequence_id=seq.id,
                            token_id=token_id,
                            token_text=self.engine.decode_tokens([token_id]),
                            finish_reason="length",
                        ))
                    else:
                        # Emit token event for streaming
                        self._emit_event(TokenEvent(
                            sequence_id=seq.id,
                            token_id=token_id,
                            token_text=self.engine.decode_tokens([token_id]),
                        ))

                    # Allocate additional pages if needed
                    self._maybe_grow_allocation(seq)

            except Exception as e:
                logger.error(f"Decode step error: {e}", exc_info=True)
                for seq in to_decode:
                    seq.mark_failed()
                    self._emit_event(TokenEvent(
                        sequence_id=seq.id,
                        finish_reason="error",
                        error=str(e),
                    ))

    def _maybe_grow_allocation(self, seq: Sequence) -> None:
        """Allocates additional pages if the sequence has grown beyond its current allocation."""
        block_size = self.scheduler.kv_manager.block_size
        current_pages = len(self.scheduler.kv_manager.pages_for_sequence(seq.id))
        needed_pages = seq.total_pages_needed(block_size)

        if needed_pages > current_pages:
            additional = needed_pages - current_pages
            if self.scheduler.kv_manager.can_allocate(additional):
                self.scheduler.kv_manager.allocate(seq.id, additional)
            else:
                # Can't grow — mark finished to avoid corruption
                # (In a more sophisticated system, this would trigger preemption)
                logger.warning(f"Cannot grow allocation for {seq.id}, marking finished")
                seq.mark_finished()
                self._emit_event(TokenEvent(
                    sequence_id=seq.id,
                    finish_reason="length",
                ))

    def _emit_event(self, event: TokenEvent) -> None:
        """Thread-safe emission of a token event to the API layer's asyncio queue."""
        queue = self._token_queues.get(event.sequence_id)
        if queue is None:
            return

        if self._event_loop is not None and not self._event_loop.is_closed():
            self._event_loop.call_soon_threadsafe(queue.put_nowait, event)
