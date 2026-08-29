"""Request/Sequence data model and state machine.

Defines the Sequence lifecycle per agents.md §3:
  PENDING → PREFILLING → DECODING → FINISHED
  DECODING/PREFILLING → FAILED (on engine error)
  any state → FINISHED (on client disconnect / eviction)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class SequenceState(Enum):
    """States in the sequence lifecycle."""
    PENDING = "pending"
    PREFILLING = "prefilling"
    DECODING = "decoding"
    FINISHED = "finished"
    FAILED = "failed"


@dataclass
class SamplingParams:
    """Per-request sampling configuration."""
    temperature: float = 0.7
    top_p: float = 0.9


@dataclass
class Sequence:
    """Represents a single generation request throughout its lifecycle.

    Tracks token state, scheduling metadata, and timing information
    needed for metrics (TTFT, TPOT).
    """
    id: str
    prompt_tokens: list[int]
    generated_tokens: list[int] = field(default_factory=list)
    state: SequenceState = SequenceState.PENDING
    max_tokens: int = 256
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    arrival_time: float = 0.0
    first_token_time: float | None = None
    # Cancellation is NOT a new state: a cancelled sequence is terminal via the
    # existing FINISHED state, with this flag distinguishing the finish reason.
    # This keeps a single terminal path (eviction/free) rather than a second
    # cancellation state machine.
    cancelled: bool = False

    def is_finished(self) -> bool:
        """Returns True if state is FINISHED or FAILED."""
        return self.state in (SequenceState.FINISHED, SequenceState.FAILED)

    def append_token(self, token_id: int) -> None:
        """Appends token_id to generated_tokens."""
        self.generated_tokens.append(token_id)

    def num_generated(self) -> int:
        """Returns the number of tokens generated so far."""
        return len(self.generated_tokens)

    def reached_max_tokens(self) -> bool:
        """Returns True if generated token count has reached max_tokens."""
        return len(self.generated_tokens) >= self.max_tokens

    def estimated_pages_needed(self, block_size: int) -> int:
        """Estimates the number of KV-cache pages needed for the prompt.

        This is the initial allocation needed to admit this sequence.
        Additional pages may be needed as generation proceeds.

        Args:
            block_size: Tokens per page.

        Returns:
            Number of pages needed for prompt tokens.
        """
        return math.ceil(len(self.prompt_tokens) / block_size)

    def total_pages_needed(self, block_size: int) -> int:
        """Total pages needed for prompt + generated tokens so far.

        Args:
            block_size: Tokens per page.

        Returns:
            Number of pages needed for all tokens.
        """
        total_tokens = len(self.prompt_tokens) + len(self.generated_tokens)
        return math.ceil(total_tokens / block_size)

    def mark_prefilling(self) -> None:
        """Transition: PENDING → PREFILLING."""
        assert self.state == SequenceState.PENDING, (
            f"Cannot prefill from state {self.state}"
        )
        self.state = SequenceState.PREFILLING

    def mark_decoding(self) -> None:
        """Transition: PREFILLING → DECODING."""
        assert self.state == SequenceState.PREFILLING, (
            f"Cannot decode from state {self.state}"
        )
        self.state = SequenceState.DECODING

    def mark_finished(self) -> None:
        """Transition: any → FINISHED."""
        self.state = SequenceState.FINISHED

    def mark_failed(self) -> None:
        """Transition: any → FAILED."""
        self.state = SequenceState.FAILED

    def mark_cancelled(self) -> None:
        """Cancel: transition to the existing terminal FINISHED state and record
        that the reason was cancellation. Does NOT introduce a new state — the
        normal eviction/free path handles a cancelled sequence exactly like any
        other finished one. Idempotent-safe: calling twice leaves it FINISHED +
        cancelled."""
        self.state = SequenceState.FINISHED
        self.cancelled = True
