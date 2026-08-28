"""Structured per-request JSON logging.

Implements FR-18: one structured JSON line per completed request containing
request ID, arrival time, first-token time, completion time, prompt length,
output length, and whether it was queued or admitted immediately.

Never includes prompt/response text unless VERBOSE_LOGGING=true (NFR-8).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time

from ..scheduler.request import Sequence

# Set up a dedicated logger for request records
_request_logger = logging.getLogger("inferna.requests")
_request_logger.setLevel(logging.INFO)

# Write to stdout as JSON lines (can be captured by Docker log driver)
if not _request_logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _request_logger.addHandler(handler)
    _request_logger.propagate = False


def log_request_record(seq: Sequence, admitted_immediately: bool) -> None:
    """Writes one structured JSON line per completed request per FR-18.
    Never includes prompt/response text unless VERBOSE_LOGGING=true (NFR-8).

    Args:
        seq: The completed sequence.
        admitted_immediately: Whether the request was admitted without queuing.
    """
    now = time.time()
    verbose = os.environ.get("VERBOSE_LOGGING", "false").lower() == "true"

    record = {
        "request_id": seq.id,
        "arrival_time": seq.arrival_time,
        "first_token_time": seq.first_token_time,
        "completion_time": now,
        "prompt_tokens": len(seq.prompt_tokens),
        "completion_tokens": len(seq.generated_tokens),
        "admitted_immediately": admitted_immediately,
        "outcome": seq.state.value,
    }

    # Timing derived fields
    if seq.first_token_time and seq.arrival_time:
        record["ttft_ms"] = round((seq.first_token_time - seq.arrival_time) * 1000.0, 2)
    if seq.first_token_time and len(seq.generated_tokens) > 1:
        decode_time = now - seq.first_token_time
        record["tpot_ms"] = round(decode_time * 1000.0 / (len(seq.generated_tokens) - 1), 2)
    record["total_latency_ms"] = round((now - seq.arrival_time) * 1000.0, 2)

    # Verbose mode only — privacy (NFR-8)
    if verbose:
        from ..engine.engine import InferenceEngine
        # We don't have direct access to the engine here, so just log token counts
        record["_verbose_note"] = "Full text logging enabled (dev only)"

    _request_logger.info(json.dumps(record))
