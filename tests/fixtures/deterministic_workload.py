"""Deterministic workload fixture for measurement/repeatability validation.

Phase 3 Step 5.7. This defines a REUSABLE, deterministic inference workload so
that future comparisons (baseline / static batching / continuous batching /
INT8 / INT4 / vLLM — all later, separately-approved phases) can run *exactly the
same* workload definition.

STRICT SCOPE:
  * This module contains ONLY the workload DEFINITION (prompts, counts, sampling,
    arrival pattern, seed). It contains NO benchmark result numbers and performs
    NO measurement or timing itself.
  * It lives under the test infrastructure (``tests/fixtures/``), NOT under
    ``benchmarks/`` and NOT under ``benchmarks/results/``.
  * Sampling defaults to GREEDY (temperature 0.0) so token outputs are
    deterministic and repeatability can be asserted exactly.

Nothing here imports a model or the engine; ``build_sequences`` takes a
tokenizer/tokenize-callable so the same definition works on any tiny CPU model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from src.scheduler.request import SamplingParams, Sequence


# Fixed, human-readable prompts of varying length (deterministic ordering).
DEFAULT_PROMPTS: tuple[str, ...] = (
    "The capital of France is",
    "Once upon a time in a land",
    "Machine learning models can",
    "In a distant future the world had",
    "Neural networks learn from data",
    "Hello world",
)


@dataclass(frozen=True)
class WorkloadSpec:
    """A fully-specified, deterministic workload definition.

    Fields:
      prompts        : ordered prompts; one request per prompt (repeated to reach
                       ``num_requests`` if fewer prompts than requests).
      num_requests   : total number of requests to generate.
      max_tokens     : max output tokens per request (all requests share this
                       unless per-request overridden by a future extension).
      temperature    : sampling temperature; 0.0 => greedy (deterministic).
      top_p          : nucleus sampling threshold.
      arrival_pattern: "all_at_once" (submit everything up front) or "staggered"
                       (submit one per scheduler step) — describes admission
                       timing for continuous-batching validation. Does NOT itself
                       perform timing.
      max_batch_size : intended scheduler max batch size for this workload.
      seed           : RNG seed for any stochastic sampling (unused when greedy).
    """

    prompts: tuple[str, ...] = DEFAULT_PROMPTS
    num_requests: int = 6
    max_tokens: int = 8
    temperature: float = 0.0
    top_p: float = 1.0
    arrival_pattern: str = "all_at_once"
    max_batch_size: int = 8
    seed: int = 1234

    def sampling_params(self) -> SamplingParams:
        return SamplingParams(temperature=self.temperature, top_p=self.top_p)

    def prompt_for(self, index: int) -> str:
        return self.prompts[index % len(self.prompts)]


def build_sequences(spec: WorkloadSpec, tokenize: Callable[[str], list[int]]) -> list[Sequence]:
    """Materialise the workload into concrete ``Sequence`` objects.

    ``tokenize`` is any callable str->list[int] (e.g. ``engine.tokenize``). Ids
    are deterministic: ``w{index}``. arrival_time is left at 0.0 (deterministic);
    real wall-clock arrival is a runtime concern, not part of the definition.
    """
    seqs: list[Sequence] = []
    sp = spec.sampling_params()
    for i in range(spec.num_requests):
        prompt = spec.prompt_for(i)
        seqs.append(
            Sequence(
                id=f"w{i}",
                prompt_tokens=tokenize(prompt),
                max_tokens=spec.max_tokens,
                sampling_params=SamplingParams(temperature=sp.temperature, top_p=sp.top_p),
                arrival_time=0.0,
            )
        )
    return seqs


# A small, canonical greedy spec used by the Step 5 repeatability tests.
GREEDY_SMOKE = WorkloadSpec(
    prompts=(
        "The capital of France is",
        "Once upon a time in a land",
        "Machine learning models can",
    ),
    num_requests=3,
    max_tokens=8,
    temperature=0.0,
    top_p=1.0,
    arrival_pattern="all_at_once",
    max_batch_size=8,
    seed=1234,
)
