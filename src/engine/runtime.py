"""ModelRuntime — a thin structural interface over the model execution backend.

Phase 1A abstraction. This is a ``typing.Protocol`` (structural typing), NOT a
base class, factory, or plugin framework. It documents the exact capabilities
the rest of Inferna already relies on from the concrete
``src.engine.engine.InferenceEngine`` so that:

  * callers (the worker loop, the API layer, tests) can depend on an interface
    rather than the concrete class, and
  * Phase 2 can introduce an alternative backend (e.g. one wired to in-kernel
    paged attention) by satisfying the SAME protocol, without another rewrite.

Design constraints (deliberately minimal):
  * Only methods/attributes the existing engine ALREADY provides and that are
    ACTUALLY used elsewhere in the codebase are declared here. No speculative
    surface area.
  * Because it is a ``runtime_checkable`` Protocol, an object "is a"
    ModelRuntime purely by having the right attributes — no inheritance and no
    change to the existing engine's behavior is required.

Scope note (honest): this interface describes model loading, tokenization, a
single batched prefill/decode step, and access to the physical KV store the
engine owns. It does NOT itself implement batching, scheduling, or paged
attention — those live in their existing modules. See docs/architecture.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:  # avoid importing torch/transformers just to type-check
    import torch

    from ..kv_cache.paged_cache import PagedKVCache
    from ..scheduler.request import Sequence


@runtime_checkable
class ModelRuntime(Protocol):
    """Structural interface satisfied by ``InferenceEngine``.

    A ModelRuntime loads a causal LM, tokenizes/detokenizes text, and executes
    ONE batched prefill and ONE batched decode step over a list of sequences,
    while owning the physical KV state those steps read and write.
    """

    # ── Lifecycle / model loading ───────────────────────────────────────────
    def load(self) -> None:
        """Load the model + tokenizer and initialize KV storage. Idempotent
        expectation: callers check ``is_loaded`` first."""
        ...

    @property
    def is_loaded(self) -> bool:
        """True once ``load()`` has completed successfully."""
        ...

    # ── Device information ──────────────────────────────────────────────────
    @property
    def device(self) -> "torch.device | None":
        """The device the model parameters live on (None before load)."""
        ...

    # ── Tokenization ────────────────────────────────────────────────────────
    def tokenize(self, text: str) -> list[int]:
        """Encode text to token ids."""
        ...

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Decode token ids back to text."""
        ...

    # ── Batched execution (the core Phase 1 capability) ─────────────────────
    def prefill(self, sequences: "list[Sequence]") -> None:
        """Run ONE batched forward pass over the prompts of all ``sequences``,
        writing each sequence's KV into physical storage."""
        ...

    def prefill_logits(self, sequences: "list[Sequence]") -> "dict[str, torch.Tensor]":
        """Like ``prefill`` but also returns the last-token logits per sequence
        id, so the first generated token can be sampled from the same pass."""
        ...

    def decode_step(self, sequences: "list[Sequence]") -> dict[str, int]:
        """Run ONE batched forward pass producing the next token id for every
        sequence, returned keyed by sequence id. Sampling uses each sequence's
        own params; no per-sequence state bleeds across the batch."""
        ...

    # ── KV state access / generation configuration ─────────────────────────
    #
    # The engine owns the physical paged KV store. Callers (scheduler/worker)
    # read utilization and length from it and release blocks on completion.
    paged_cache: "PagedKVCache | None"

    def evict_kv_cache(self, sequence_id: str) -> None:
        """Release one sequence's physical KV blocks (on completion/eviction)."""
        ...

    def clear_kv_caches(self) -> None:
        """Release all physical KV blocks (reset between runs)."""
        ...
