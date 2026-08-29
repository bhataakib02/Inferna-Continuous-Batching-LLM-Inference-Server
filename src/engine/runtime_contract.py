"""Phase 3 Step 2 — a single typed *view* over the already-authoritative runtime
state. NO duplicate state is introduced here.

Why this module exists
----------------------
Before Phase 3, the runtime state was spread across three authoritative owners
(and this remains true — we did NOT change ownership):

* ``Sequence``            — authoritative *sequence* state (tokens, position via
                            token counts, stopping via max_tokens/state,
                            per-sequence sampling params).  (src/scheduler/request.py)
* ``PagedKVCache``        — authoritative *physical KV storage* + block tables +
                            ownership.                        (src/kv_cache/paged_cache.py)
* ``KVCacheManager``      — admission-time page *accounting* only (no tensors).
                            (src/kv_cache/manager.py)

The audit (docs/phase3_execution_audit.md) found these are correct and must not
be rewritten. What was missing was a *single, typed contract* that describes,
in one place, what a batched step consumes and produces and how per-sequence
runtime facts (position, stopping, sampling, KV location) are derived from the
authoritative objects.

This module provides exactly that — a **read-only projection / reference layer**:

* ``ModelMetadata``  — immutable model/cache dimensions read from the engine.
* ``KVStateRef``     — a typed *reference* to where a sequence's KV lives in the
                       PagedKVCache (block table + length). It holds NO tensors;
                       it is a pointer into the authoritative store.
* ``SequenceView``   — a read-only typed view over ONE ``Sequence`` (+ optional
                       ``PagedKVCache``) exposing position/stopping/sampling/KV
                       facts. It stores a reference to the Sequence; it does not
                       copy or shadow its mutable state.
* ``BatchInput`` / ``BatchOutput`` — typed descriptors of one batched step,
                       built from real runtime state (used for the runtime
                       contract and instrumentation, not as a second state store).
* ``RuntimeContract`` / ``KVStore`` — ``Protocol``s documenting the surface the
                       engine and physical cache already satisfy.

Hard rules honored (Step 2 constraints):
* ``Sequence`` stays the authoritative sequence-state object.
* ``PagedKVCache`` stays the authoritative physical KV storage.
* ``KVCacheManager`` stays admission accounting.
* No second sequence-state model. No second authoritative KV representation.
* Backward compatible: nothing here changes existing Phase 1/2 signatures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Sequence as TSequence, runtime_checkable

if TYPE_CHECKING:  # avoid importing torch/transformers for type-checking only
    import torch

from ..scheduler.request import SamplingParams, Sequence, SequenceState

__all__ = [
    "ModelMetadata",
    "KVStateRef",
    "SequenceView",
    "BatchInput",
    "BatchOutput",
    "KVStore",
    "RuntimeContract",
    "make_sequence_views",
]


# ── Model metadata ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelMetadata:
    """Immutable description of the loaded model + physical KV cache geometry.

    Read from the engine/config once; a value object, not mutable runtime state.
    ``num_kv_heads`` may be < ``num_attention_heads`` (GQA) — never assume equal.
    """

    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: str
    device: str
    block_size: int
    num_blocks: int
    num_attention_heads: int | None = None

    @classmethod
    def from_engine(cls, engine) -> "ModelMetadata":
        """Build metadata from a loaded engine without duplicating any tensors.

        Uses the engine's own dimension helper and physical cache so there is a
        single derivation of the geometry.
        """
        num_layers, num_kv_heads, head_dim = engine._model_dims()
        pc = engine.paged_cache
        if pc is None:
            raise RuntimeError("engine has no paged_cache; call engine.load() first")
        cfg = getattr(engine.model, "config", None)
        n_attn = None
        if cfg is not None:
            n_attn = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None)
        return cls(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=str(pc.dtype),
            device=str(pc.device),
            block_size=pc.block_size,
            num_blocks=pc.num_blocks,
            num_attention_heads=int(n_attn) if n_attn is not None else None,
        )


# ── KV state reference (a pointer, never storage) ──────────────────────────────

@dataclass(frozen=True)
class KVStateRef:
    """A typed *reference* to a sequence's KV state inside the PagedKVCache.

    Holds only the sequence id, its physical block table (a copy of the *ids*,
    not tensors), and its context length. It deliberately holds NO K/V tensors:
    the PagedKVCache remains the single source of truth for stored KV.
    """

    sequence_id: str
    physical_blocks: tuple[int, ...]
    context_length: int

    @classmethod
    def from_cache(cls, cache, sequence_id: str) -> "KVStateRef":
        """Snapshot the *location* (not the contents) of a sequence's KV."""
        return cls(
            sequence_id=sequence_id,
            physical_blocks=tuple(cache.blocks_for_sequence(sequence_id)),
            context_length=cache.sequence_length(sequence_id),
        )


# ── Per-sequence read-only view over the authoritative Sequence ────────────────

@dataclass(frozen=True)
class SequenceView:
    """Read-only typed view of ONE authoritative ``Sequence`` (+ optional cache).

    This is a *reference wrapper*, not a copy: ``seq`` points at the live
    ``Sequence`` object, and all properties are derived on access. Mutating the
    underlying ``Sequence`` (append_token, mark_finished, ...) is immediately
    reflected here. No sequence state is duplicated or shadowed.
    """

    seq: Sequence
    kv: KVStateRef | None = None

    # ── identity ──
    @property
    def id(self) -> str:
        return self.seq.id

    # ── token history (authoritative: Sequence) ──
    @property
    def prompt_tokens(self) -> list[int]:
        return self.seq.prompt_tokens

    @property
    def generated_tokens(self) -> list[int]:
        return self.seq.generated_tokens

    @property
    def last_token_id(self) -> int:
        """The token that seeds the next decode step for this sequence."""
        return (
            self.seq.generated_tokens[-1]
            if self.seq.generated_tokens
            else self.seq.prompt_tokens[-1]
        )

    # ── position information (per-sequence) ──
    @property
    def context_length(self) -> int:
        """Number of tokens already in KV context. Prefer the authoritative KV
        length when a KV ref is present; otherwise fall back to the sequence's
        own token count (prompt + generated)."""
        if self.kv is not None:
            return self.kv.context_length
        return len(self.seq.prompt_tokens) + len(self.seq.generated_tokens)

    @property
    def next_position(self) -> int:
        """Absolute position id of the next token to be produced == context length."""
        return self.context_length

    # ── stopping state (per-sequence) ──
    @property
    def state(self) -> SequenceState:
        return self.seq.state

    @property
    def is_finished(self) -> bool:
        return self.seq.is_finished()

    @property
    def reached_max_tokens(self) -> bool:
        return self.seq.reached_max_tokens()

    @property
    def max_tokens(self) -> int:
        return self.seq.max_tokens

    # ── sampling parameters (per-sequence) ──
    @property
    def sampling_params(self) -> SamplingParams:
        return self.seq.sampling_params

    # ── KV mapping (per-sequence; authoritative: PagedKVCache) ──
    @property
    def physical_blocks(self) -> tuple[int, ...]:
        return self.kv.physical_blocks if self.kv is not None else ()


def make_sequence_views(
    sequences: TSequence[Sequence], cache=None
) -> list[SequenceView]:
    """Build read-only views for a batch of authoritative sequences.

    If ``cache`` (a PagedKVCache) is given and owns the sequence, a KVStateRef
    is attached so position/KV facts come from the physical store. Otherwise the
    view falls back to the sequence's own token counts. No state is copied.
    """
    views: list[SequenceView] = []
    for seq in sequences:
        kv = None
        if cache is not None and cache.has_sequence(seq.id):
            kv = KVStateRef.from_cache(cache, seq.id)
        views.append(SequenceView(seq=seq, kv=kv))
    return views


# ── Batch input / output descriptors (derived from real state) ─────────────────

@dataclass(frozen=True)
class BatchInput:
    """Typed description of the sequences participating in one batched step.

    Built from real ``SequenceView``s. It carries references/derived facts only;
    the engine still builds the actual padded tensors from the authoritative
    objects. This type is the *contract* + instrumentation surface, not a tensor
    container.
    """

    views: tuple[SequenceView, ...]

    @property
    def sequence_ids(self) -> list[str]:
        return [v.id for v in self.views]

    @property
    def batch_size(self) -> int:
        return len(self.views)

    @property
    def context_lengths(self) -> list[int]:
        return [v.context_length for v in self.views]

    @property
    def position_ids(self) -> list[int]:
        """Per-sequence absolute position of the next token (decode)."""
        return [v.next_position for v in self.views]

    @property
    def last_token_ids(self) -> list[int]:
        return [v.last_token_id for v in self.views]

    @classmethod
    def from_sequences(cls, sequences: TSequence[Sequence], cache=None) -> "BatchInput":
        return cls(views=tuple(make_sequence_views(sequences, cache)))


@dataclass(frozen=True)
class BatchOutput:
    """Typed description of one batched step's result: the token sampled for each
    sequence id. Mirrors the engine's ``decode_step`` return (``dict[str, int]``)
    in a typed, order-preserving form for the runtime contract/instrumentation.
    """

    sequence_ids: tuple[str, ...]
    sampled_token_ids: tuple[int, ...]

    def as_dict(self) -> dict[str, int]:
        return dict(zip(self.sequence_ids, self.sampled_token_ids))

    @classmethod
    def from_dict(cls, sequence_ids: TSequence[str], result: dict[str, int]) -> "BatchOutput":
        ids = tuple(sequence_ids)
        return cls(sequence_ids=ids, sampled_token_ids=tuple(result[i] for i in ids))


# ── Protocols documenting the surfaces the existing objects already satisfy ────

@runtime_checkable
class KVStore(Protocol):
    """The authoritative physical KV surface. ``PagedKVCache`` already satisfies
    this structurally — this Protocol documents the contract without changing it."""

    num_layers: int
    num_blocks: int
    block_size: int
    num_heads: int
    head_dim: int

    def has_sequence(self, sequence_id: str) -> bool: ...
    def blocks_for_sequence(self, sequence_id: str) -> list[int]: ...
    def sequence_length(self, sequence_id: str) -> int: ...
    def allocate(self, sequence_id: str, n_blocks: int) -> list[int]: ...
    def append(self, sequence_id: str, layer_kv) -> None: ...
    def gather(self, sequence_id: str): ...
    def free(self, sequence_id: str) -> None: ...
    def num_free_blocks(self) -> int: ...
    def utilization(self) -> float: ...


@runtime_checkable
class RuntimeContract(Protocol):
    """The batched-execution surface the runtime must provide. ``InferenceEngine``
    already satisfies this structurally (it *is* a ``ModelRuntime`` per
    src/engine/runtime.py). This Protocol adds the Phase 3 view/contract types on
    top without altering the engine.

    Backward compatibility: this is a *superset description*; the engine's
    concrete ``prefill``/``decode_step`` signatures are unchanged.
    """

    @property
    def is_loaded(self) -> bool: ...

    def tokenize(self, text: str) -> list[int]: ...
    def decode_tokens(self, token_ids: list[int]) -> str: ...

    # The existing batched surface (unchanged):
    def prefill(self, sequences: "list[Sequence]") -> None: ...
    def prefill_logits(self, sequences: "list[Sequence]") -> "dict[str, torch.Tensor]": ...
    def decode_step(self, sequences: "list[Sequence]") -> dict[str, int]: ...

    # Authoritative KV store handle:
    paged_cache: "KVStore | None"

    def evict_kv_cache(self, sequence_id: str) -> None: ...
    def clear_kv_caches(self) -> None: ...
