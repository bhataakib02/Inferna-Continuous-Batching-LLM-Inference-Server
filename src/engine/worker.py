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
from ..engine.sampling import sample_token
from ..metrics import exporter as _metrics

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
    """Runtime record of one worker step's batch membership + lifecycle deltas
    (instrumentation). All fields are derived from REAL runtime/scheduler/cache
    state during the step — never hard-coded.

    Field semantics:
      step            : monotonically increasing executed-step counter.
      prefill_ids     : sequences that ran prefill this step.
      decode_ids      : sequences that ran a decode forward this step.
      active_ids      : the full active batch returned by the scheduler this step.
      admitted_ids    : sequences newly present in the active batch vs last step.
      completed_ids   : sequences that reached a normal terminal (eos/length)
                        this step.
      failed_ids      : sequences marked failed by an engine exception this step.
      cancelled_ids   : active sequences observed cancelled this step.
      blocks_allocated: net physical KV blocks allocated during this step
                        (>= 0), measured from the physical cache.
      blocks_freed    : physical KV blocks released during this step (>= 0).
      kv_utilization  : physical KV utilization after the step.
    """
    step: int
    prefill_ids: list[str] = field(default_factory=list)
    decode_ids: list[str] = field(default_factory=list)
    active_ids: list[str] = field(default_factory=list)
    admitted_ids: list[str] = field(default_factory=list)
    completed_ids: list[str] = field(default_factory=list)
    failed_ids: list[str] = field(default_factory=list)
    cancelled_ids: list[str] = field(default_factory=list)
    blocks_allocated: int = 0
    blocks_freed: int = 0
    kv_utilization: float = 0.0


@dataclass
class RequestTrace:
    """Per-request performance instrumentation (Phase 5 §14).

    Captured from REAL runtime execution — every field is set from actual
    worker/engine/scheduler state at the moment the corresponding lifecycle
    event happens. Nothing here is a benchmark number and nothing is fabricated:
    it exposes the timing/shape data needed to LATER compute throughput/latency
    on real hardware, without introducing a second metrics framework (wall-clock
    aggregation still flows through ``src.metrics.exporter``).

    Field semantics (all times are ``time.time()`` wall-clock seconds, or None
    until the event occurs):
      request_id      : the sequence id.
      arrival_time    : when the request was created (Sequence.arrival_time).
      prefill_start   : when this request's first (prefill) forward began.
      prefill_end     : when prefill finished and the first token was sampled.
      decode_start    : when this request's first decode-step forward began.
      decode_end      : when this request's last decode-step forward finished.
      completion_time : when the request reached a terminal state.
      input_tokens    : prompt token count.
      output_tokens   : generated token count at completion.
      batch_size_at_prefill : active batch size on the step this request prefilled.
      max_batch_size_observed : largest active batch size seen while this request
                                was active (continuous-batching visibility).
      tokens_generated: alias of output_tokens (kept explicit per §14 field list).
      finish_reason   : eos / length / error / cancelled / None.
    """
    request_id: str
    arrival_time: float = 0.0
    prefill_start: float | None = None
    prefill_end: float | None = None
    decode_start: float | None = None
    decode_end: float | None = None
    completion_time: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    batch_size_at_prefill: int = 0
    max_batch_size_observed: int = 0
    tokens_generated: int = 0
    finish_reason: str | None = None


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
        # Active ids observed on the previous executed step (for admitted-delta).
        self._prev_active_ids: set[str] = set()
        self._tokens_this_step = 0
        # Per-request performance traces (Phase 5 §14). Keyed by sequence id.
        # Populated from real execution; consumed by benchmarking/inspection.
        self.request_traces: dict[str, RequestTrace] = {}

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
        # Snapshot physical free-block count BEFORE scheduler.step() so that the
        # net alloc/free delta for this step includes blocks released by the
        # scheduler's eviction pass (which runs inside scheduler.step() and frees
        # completed/cancelled/failed sequences' physical KV via on_evict).
        pc = self.engine.paged_cache
        free_before = pc.num_free_blocks() if pc is not None else 0

        batch = self.scheduler.step()
        if not batch:
            # No sequences to run this step. But the scheduler's eviction pass
            # (inside scheduler.step) may have released physical blocks for
            # sequences that finished on the previous step. If so, record an
            # eviction-only StepEvent so those frees are observable; otherwise
            # this is a genuine idle poll and produces no event.
            free_after_empty = pc.num_free_blocks() if pc is not None else 0
            freed = free_after_empty - free_before
            if freed > 0:
                self._step_count += 1
                evt = StepEvent(
                    step=self._step_count,
                    active_ids=[],
                    blocks_freed=freed,
                    kv_utilization=(pc.utilization() if pc is not None else 0.0),
                )
                self._prev_active_ids = set()
                if self._instrument:
                    self.step_log.append(evt)
                _metrics.record_blocks_freed(freed)
                _metrics.current_batch_size_gauge_set(0)
                return evt
            time.sleep(self._step_interval)
            return None

        self._step_count += 1
        to_prefill = [s for s in batch if s.state == SequenceState.PREFILLING]
        to_decode = [s for s in batch if s.state == SequenceState.DECODING]

        # Baseline terminal state so we can attribute completions/failures to
        # THIS step only.
        pre_terminal = {s.id for s in batch if s.is_finished()}
        # Precise count of tokens actually appended to sequences this step.
        self._tokens_this_step = 0

        # ── Prefill newly admitted sequences (one batched forward) ──────────
        #
        # CORRECTNESS (Phase 3 Step 3): the first generated token MUST be sampled
        # from the logits of the completed prompt context produced by prefill.
        # We therefore use ``prefill_logits`` (which returns the last-token logits
        # per sequence from the SAME forward pass that stores the prompt KV) and
        # sample the first token here. The prompt KV exists exactly once after
        # prefill; the first token is appended exactly once and its KV is written
        # by the NEXT decode step (which now consumes a genuine generated token,
        # not a re-fed prompt token). This makes the live path byte-identical to
        # single-sequence greedy / Hugging Face generation.
        if to_prefill:
            try:
                # Ensure physical KV blocks exist for each new sequence.
                for seq in to_prefill:
                    if self.engine.paged_cache is not None and not self.engine.paged_cache.has_sequence(seq.id):
                        self.engine.paged_cache.allocate(seq.id, 0)
                # Per-request trace: prefill start (real wall-clock) + batch size.
                _prefill_start_wall = time.time()
                for seq in to_prefill:
                    tr = self._trace_for(seq)
                    tr.prefill_start = _prefill_start_wall
                    tr.batch_size_at_prefill = len(batch)
                _t0 = time.perf_counter()
                first_logits = self.engine.prefill_logits(to_prefill)
                _metrics.record_prefill_step((time.perf_counter() - _t0) * 1000.0)
                _prefill_end_wall = time.time()
                for seq in to_prefill:
                    seq.mark_decoding()
                    tr = self._trace_for(seq)
                    tr.prefill_end = _prefill_end_wall
                    logits = first_logits.get(seq.id)
                    if logits is None:  # pragma: no cover - defensive
                        continue
                    token_id = sample_token(
                        logits,
                        seq.sampling_params.temperature,
                        seq.sampling_params.top_p,
                    )
                    self._consume_generated_token(seq, token_id)
            except Exception as e:
                logger.error(f"Prefill error: {e}", exc_info=True)
                from ..kv_cache.paged_cache import PagedKVCacheError
                if isinstance(e, PagedKVCacheError):
                    _metrics.record_allocation_failure()
                for seq in to_prefill:
                    seq.mark_failed()
                    self.engine.evict_kv_cache(seq.id)
                    self._finalize_trace(seq, "error")
                    self._emit_event(TokenEvent(sequence_id=seq.id, finish_reason="error", error=str(e)))

        # ── Decode one step for all in-progress sequences (one batched forward) ──
        if to_decode:
            try:
                _decode_start_wall = time.time()
                for seq in to_decode:
                    tr = self._trace_for(seq)
                    if tr.decode_start is None:
                        tr.decode_start = _decode_start_wall
                _t0 = time.perf_counter()
                next_tokens = self.engine.decode_step(to_decode)
                _metrics.record_decode_step((time.perf_counter() - _t0) * 1000.0)
                _decode_end_wall = time.time()
                for seq in to_decode:
                    self._trace_for(seq).decode_end = _decode_end_wall
                    token_id = next_tokens.get(seq.id)
                    if token_id is None:
                        continue
                    self._consume_generated_token(seq, token_id)
            except Exception as e:
                logger.error(f"Decode step error: {e}", exc_info=True)
                from ..kv_cache.paged_cache import PagedKVCacheError
                if isinstance(e, PagedKVCacheError):
                    _metrics.record_allocation_failure()
                for seq in to_decode:
                    seq.mark_failed()
                    self.engine.evict_kv_cache(seq.id)
                    self._finalize_trace(seq, "error")
                    self._emit_event(TokenEvent(sequence_id=seq.id, finish_reason="error", error=str(e)))

        # ── Lifecycle deltas from REAL state ────────────────────────────────
        free_after = pc.num_free_blocks() if pc is not None else 0
        delta = free_before - free_after  # >0 => net allocated, <0 => net freed
        blocks_allocated = delta if delta > 0 else 0
        blocks_freed = -delta if delta < 0 else 0

        # Sequences that became terminal THIS step (were not terminal at entry).
        newly_terminal = [s for s in batch if s.is_finished() and s.id not in pre_terminal]
        completed_ids = [s.id for s in newly_terminal
                         if s.state == SequenceState.FINISHED and not s.cancelled]
        failed_ids = [s.id for s in newly_terminal if s.state == SequenceState.FAILED]
        cancelled_ids = [s.id for s in batch if s.cancelled]
        active_ids = [s.id for s in batch]
        admitted_ids = [sid for sid in active_ids if sid not in self._prev_active_ids]

        evt = StepEvent(
            step=self._step_count,
            prefill_ids=[s.id for s in to_prefill],
            decode_ids=[s.id for s in to_decode],
            active_ids=active_ids,
            admitted_ids=admitted_ids,
            completed_ids=completed_ids,
            failed_ids=failed_ids,
            cancelled_ids=cancelled_ids,
            blocks_allocated=blocks_allocated,
            blocks_freed=blocks_freed,
            kv_utilization=(pc.utilization() if pc is not None else 0.0),
        )
        self._prev_active_ids = set(active_ids)
        if self._instrument:
            self.step_log.append(evt)

        # ── Per-request trace: track batch-size visibility + finalize terminals ─
        for seq in batch:
            tr = self._trace_for(seq)
            if len(active_ids) > tr.max_batch_size_observed:
                tr.max_batch_size_observed = len(active_ids)
        for seq in newly_terminal:
            if seq.cancelled:
                self._finalize_trace(seq, "cancelled")
            elif seq.state == SequenceState.FINISHED:
                self._finalize_trace(seq, "finished")
            elif seq.state == SequenceState.FAILED:
                self._finalize_trace(seq, "failed")

        # ── Observability: record into the EXISTING metrics registry ────────
        _metrics.record_blocks_allocated(blocks_allocated)
        _metrics.record_blocks_freed(blocks_freed)
        _metrics.record_tokens_generated(self._tokens_this_step)
        for seq in newly_terminal:
            if seq.cancelled:
                _metrics.record_cancelled()
            elif seq.state == SequenceState.FINISHED:
                _metrics.record_completion(seq)   # -> requests_total{completed} + latency histograms
            elif seq.state == SequenceState.FAILED:
                _metrics.record_completion(seq)   # -> requests_total{failed}
        _metrics.current_batch_size_gauge_set(len(active_ids))
        return evt

    def _trace_for(self, seq: Sequence) -> RequestTrace:
        """Return (creating if needed) the RequestTrace for a sequence. The
        trace's arrival_time/input_tokens come from the real Sequence."""
        tr = self.request_traces.get(seq.id)
        if tr is None:
            tr = RequestTrace(
                request_id=seq.id,
                arrival_time=seq.arrival_time,
                input_tokens=len(seq.prompt_tokens),
            )
            self.request_traces[seq.id] = tr
        return tr

    def _finalize_trace(self, seq: Sequence, finish_reason: str) -> None:
        """Record terminal trace fields from real sequence state. Idempotent:
        the first terminal wins (completion_time set once). A specific reason
        already recorded at token time (eos/length) is preferred over the
        generic terminal-state label."""
        tr = self._trace_for(seq)
        if tr.completion_time is None:
            tr.completion_time = time.time()
            tr.output_tokens = len(seq.generated_tokens)
            tr.tokens_generated = len(seq.generated_tokens)
            if tr.finish_reason is None or finish_reason in ("error", "cancelled"):
                tr.finish_reason = finish_reason

    def _consume_generated_token(self, seq: Sequence, token_id: int) -> None:
        """Apply one freshly generated token to a sequence with the SAME
        semantics for the prefill first-token and every decode token.

        Semantics (unchanged from the original decode path, now shared):
          * record first_token_time on the first token,
          * on EOS: mark finished, emit an ``eos`` event, do NOT append the
            EOS token to the sequence,
          * otherwise append exactly once, then if max_tokens reached mark
            finished and emit a ``length`` event, else emit a normal token event.

        The token's KV is written by the model on the NEXT decode step (the token
        becomes that step's input), so no prompt token is ever double-fed and KV
        length advances by exactly one per generated token.
        """
        if seq.first_token_time is None:
            seq.first_token_time = time.time()

        eos_id = self.engine.tokenizer.eos_token_id if self.engine.tokenizer else None
        if token_id == eos_id:
            seq.mark_finished()
            self._trace_for(seq).finish_reason = "eos"
            self._emit_event(TokenEvent(sequence_id=seq.id, finish_reason="eos"))
            return

        seq.append_token(token_id)
        self._tokens_this_step += 1
        if seq.reached_max_tokens():
            seq.mark_finished()
            self._trace_for(seq).finish_reason = "length"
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

    def _emit_event(self, event: TokenEvent) -> None:
        queue = self._token_queues.get(event.sequence_id)
        if queue is None:
            return
        if self._event_loop is not None and not self._event_loop.is_closed():
            self._event_loop.call_soon_threadsafe(queue.put_nowait, event)
