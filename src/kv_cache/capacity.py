"""KV capacity contract — the tensor-free admission surface.

Phase 4 Step 4A-pre (allocator reconciliation). This module defines the ONLY
thing the ``Scheduler`` is allowed to know about KV memory:

* ``ProjectedKVRequirement`` — an immutable value object describing, in *blocks*,
  how much a request needs and how much of that is NEW physical allocation.
* ``KVCapacityView`` — a ``runtime_checkable`` ``Protocol`` (same idiom as
  ``src/engine/runtime.py``'s ``ModelRuntime`` and
  ``src/engine/runtime_contract.py``'s ``KVStore``) exposing *integers* and the
  value object above — never tensors, block tables, or refcounts.

Why this exists (see docs/phase4_allocator_reconciliation.md, approved):
Before Phase 4 there were two allocators — ``PagedKVCache`` (physical source of
truth) and ``KVCacheManager`` (an independent accounting free list used by the
Scheduler for admission). They could drift, and prefix reuse makes the drift
harmful (the number of NEW physical blocks required can be smaller than the
logical requirement). The fix is a single physical source of truth
(``PagedKVCache``) plus this narrow, tensor-free contract the Scheduler depends
on. The Scheduler asks *"can this request be admitted given the physical KV
resources that will actually be required?"* without seeing any tensor detail.

Step 4A-pre scope (IMPORTANT): there is **no** prefix reuse, refcounting,
sharing, prefix index, COW, or eviction yet. Therefore, for every request,
``reusable_blocks == 0`` and ``new_blocks_required == total_blocks``, and
``reclaimable_blocks() == 0``. This preserves existing behavior exactly while
introducing the interface later Phase 4 steps will light up. No fake prefix-cache
behavior is created merely to satisfy the interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

__all__ = ["ProjectedKVRequirement", "KVCapacityView", "compute_total_blocks"]


def compute_total_blocks(num_prompt_tokens: int, block_size: int) -> int:
    """Logical blocks a prompt of ``num_prompt_tokens`` needs at ``block_size``.

    ``ceil(N / B)`` — identical to ``Sequence.estimated_pages_needed`` so the
    no-reuse case is numerically unchanged from Phase 1-3.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if num_prompt_tokens < 0:
        raise ValueError("num_prompt_tokens must be non-negative")
    return math.ceil(num_prompt_tokens / block_size)


@dataclass(frozen=True)
class ProjectedKVRequirement:
    """Immutable projection of a request's KV requirement, in physical blocks.

    Fields:
      total_blocks:        logical blocks the whole prompt needs (``ceil(N/B)``).
      reusable_blocks:     complete shared prefix blocks already resident that
                           cost ZERO new physical allocation. Always 0 in
                           Step 4A-pre (no prefix reuse yet).
      new_blocks_required: physical blocks that must be newly allocated
                           (``total_blocks - reusable_blocks``). Equals
                           ``total_blocks`` in Step 4A-pre.

    Invariant: ``0 <= reusable_blocks <= total_blocks`` and
    ``new_blocks_required == total_blocks - reusable_blocks``.
    """

    total_blocks: int
    reusable_blocks: int
    new_blocks_required: int

    def __post_init__(self) -> None:
        if self.total_blocks < 0:
            raise ValueError("total_blocks must be non-negative")
        if not (0 <= self.reusable_blocks <= self.total_blocks):
            raise ValueError("reusable_blocks must be in [0, total_blocks]")
        if self.new_blocks_required != self.total_blocks - self.reusable_blocks:
            raise ValueError(
                "new_blocks_required must equal total_blocks - reusable_blocks"
            )

    @classmethod
    def no_reuse(cls, total_blocks: int) -> "ProjectedKVRequirement":
        """Build a projection with no prefix reuse (the Step 4A-pre behavior):
        ``reusable_blocks = 0`` and ``new_blocks_required = total_blocks``."""
        return cls(
            total_blocks=total_blocks,
            reusable_blocks=0,
            new_blocks_required=total_blocks,
        )


@runtime_checkable
class KVCapacityView(Protocol):
    """Tensor-free admission surface the ``Scheduler`` depends on.

    ``PagedKVCache`` satisfies this structurally (Step 4A-pre adds the three
    methods below to it). The Scheduler sees only ``block_size`` and integer /
    value-object results — never tensors, block tables, or refcounts.
    """

    block_size: int

    def free_blocks(self) -> int:
        """Number of physical blocks immediately free for new allocation."""
        ...

    def reclaimable_blocks(self) -> int:
        """Physical blocks that are not immediately free but could be reclaimed
        on demand (zero-active cache-resident blocks). Always 0 until Phase 4
        eviction exists."""
        ...

    def projected_new_blocks(
        self, prompt_token_ids: list[int]
    ) -> ProjectedKVRequirement:
        """Project the block requirement for a prompt. In Step 4A-pre this always
        reports no reuse (``reusable_blocks == 0``)."""
        ...

    def can_admit(
        self,
        req: ProjectedKVRequirement,
        *,
        generation_reserve_blocks: int = 0,
    ) -> bool:
        """True if ``req.new_blocks_required + generation_reserve_blocks`` can be
        satisfied from currently available capacity (free + reclaimable).

        With ``generation_reserve_blocks == 0`` and ``reclaimable_blocks() == 0``
        (the Step 4A-pre defaults) this reduces to
        ``req.new_blocks_required <= free_blocks()`` — the same predicate the old
        ``KVCacheManager.can_allocate`` provided for the prompt-only requirement.
        """
        ...
