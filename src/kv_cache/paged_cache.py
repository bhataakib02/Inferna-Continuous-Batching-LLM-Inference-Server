"""Physical paged KV cache — real tensor storage mapped through a block table.

This module implements a *genuine* paged KV cache: it owns pre-allocated
physical K/V tensor storage and maps each sequence's logical token positions
to physical block slots. Writing a sequence's KV state copies real tensor data
into the physical blocks it owns; reading reconstructs a per-sequence
contiguous view (a transformers ``DynamicCache``) by gathering from those
physical blocks so the stock Hugging Face attention can consume it.

Design and its HONEST limitation
--------------------------------
vLLM-style PagedAttention performs attention *directly* over non-contiguous
physical blocks inside a custom CUDA kernel. Stock Hugging Face models do NOT
expose a block-table hook into their attention; they expect a contiguous
per-layer ``(batch, heads, seq, head_dim)`` tensor. Rewriting every model's
attention kernel is out of scope and would be model-specific.

Therefore this implementation:

* stores KV in real, bounded, pre-allocated physical blocks,
* allocates / frees / reuses those blocks with strict accounting,
* enforces bounds, double-free and use-after-free protection,
* and, at model-execution time, *gathers* the physical blocks belonging to a
  sequence into a contiguous tensor view to feed HF attention.

This is a real physical paging layer with a contiguous-gather bridge to the
model. It is NOT in-kernel paged attention. Do not describe it as full
vLLM PagedAttention. See docs/architecture.md §"KV cache" for the exact
limitation.
"""

from __future__ import annotations

import threading

import torch


class PagedKVCacheError(RuntimeError):
    """Raised on KV-cache misuse: bounds violation, use-after-free, exhaustion."""


class PagedKVCache:
    """Owns physical K/V block storage and per-sequence block tables.

    Physical storage layout (per layer, for K and V separately)::

        tensor shape = (num_blocks, block_size, num_heads, head_dim)

    A *block* holds ``block_size`` token slots. Each sequence owns an ordered
    list of physical block ids (its block table). Logical token position ``t``
    of a sequence lives in::

        block_table[t // block_size] , slot (t % block_size)

    Correctness invariants (enforced by unit tests):
    - A block id is never in both the free list and any block table.
    - len(free_blocks) + sum(len(table) for table in block_tables.values())
      == num_blocks, always.
    - free() is idempotent: freeing an unknown/already-freed sequence is a no-op.
    - Writing or reading beyond a sequence's allocated capacity raises
      PagedKVCacheError (no silent out-of-bounds access).
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")

        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        # Physical storage: one K and one V tensor per layer.
        # Shape: (num_blocks, block_size, num_heads, head_dim)
        self._k_blocks: list[torch.Tensor] = [
            torch.zeros(
                (num_blocks, block_size, num_heads, head_dim),
                dtype=dtype,
                device=self.device,
            )
            for _ in range(num_layers)
        ]
        self._v_blocks: list[torch.Tensor] = [
            torch.zeros(
                (num_blocks, block_size, num_heads, head_dim),
                dtype=dtype,
                device=self.device,
            )
            for _ in range(num_layers)
        ]

        self._free_blocks: list[int] = list(range(num_blocks))
        # sequence_id -> ordered list of physical block ids
        self._block_tables: dict[str, list[int]] = {}
        # sequence_id -> number of tokens actually written (context length)
        self._seq_lengths: dict[str, int] = {}
        self._lock = threading.RLock()

    # ── Capacity / accounting ────────────────────────────────────────────────

    def num_free_blocks(self) -> int:
        with self._lock:
            return len(self._free_blocks)

    def can_allocate(self, n_blocks: int) -> bool:
        with self._lock:
            return len(self._free_blocks) >= n_blocks

    def utilization(self) -> float:
        with self._lock:
            used = self.num_blocks - len(self._free_blocks)
            return used / self.num_blocks if self.num_blocks else 0.0

    def blocks_for_sequence(self, sequence_id: str) -> list[int]:
        with self._lock:
            return list(self._block_tables.get(sequence_id, []))

    def sequence_length(self, sequence_id: str) -> int:
        with self._lock:
            return self._seq_lengths.get(sequence_id, 0)

    def has_sequence(self, sequence_id: str) -> bool:
        with self._lock:
            return sequence_id in self._block_tables

    # ── Allocation / release ──────────────────────────────────────────────────

    def allocate(self, sequence_id: str, n_blocks: int) -> list[int]:
        """Allocate n_blocks physical blocks and append them to the sequence's
        block table. Growing an existing sequence appends new blocks.

        Raises PagedKVCacheError if insufficient blocks are free.
        """
        if n_blocks < 0:
            raise ValueError("n_blocks must be non-negative")
        with self._lock:
            if len(self._free_blocks) < n_blocks:
                raise PagedKVCacheError(
                    f"Cannot allocate {n_blocks} blocks: only "
                    f"{len(self._free_blocks)} free."
                )
            allocated = [self._free_blocks.pop() for _ in range(n_blocks)]
            table = self._block_tables.setdefault(sequence_id, [])
            table.extend(allocated)
            self._seq_lengths.setdefault(sequence_id, 0)
            return allocated

    def ensure_capacity(self, sequence_id: str, n_tokens: int) -> None:
        """Ensure the sequence owns enough blocks to hold n_tokens tokens.

        Allocates additional blocks as needed. Raises PagedKVCacheError if the
        pool cannot satisfy the growth (exhaustion).
        """
        with self._lock:
            have_blocks = len(self._block_tables.get(sequence_id, []))
            need_blocks = (n_tokens + self.block_size - 1) // self.block_size
            if need_blocks > have_blocks:
                self.allocate(sequence_id, need_blocks - have_blocks)

    def free(self, sequence_id: str) -> None:
        """Release all blocks owned by a sequence back to the free pool.

        Idempotent: freeing an unknown/already-freed sequence is a no-op
        (double-free safe). After free, the sequence's blocks may be reused
        by other sequences; any subsequent read/write for this sequence
        raises PagedKVCacheError (use-after-free protection).
        """
        with self._lock:
            table = self._block_tables.pop(sequence_id, None)
            if table is None:
                return  # idempotent no-op
            self._seq_lengths.pop(sequence_id, None)
            self._free_blocks.extend(table)

    def reset(self) -> None:
        """Release everything back to the free pool."""
        with self._lock:
            self._block_tables.clear()
            self._seq_lengths.clear()
            self._free_blocks = list(range(self.num_blocks))

    # ── Physical read / write ──────────────────────────────────────────────────

    def _physical_index(self, table: list[int], token_pos: int) -> tuple[int, int]:
        """Map a logical token position to (block_id, slot). Bounds-checked."""
        block_idx = token_pos // self.block_size
        slot = token_pos % self.block_size
        if block_idx >= len(table):
            raise PagedKVCacheError(
                f"token position {token_pos} out of allocated range "
                f"({len(table)} blocks, capacity {len(table) * self.block_size})"
            )
        return table[block_idx], slot

    def append(
        self,
        sequence_id: str,
        layer_kv: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Append KV state for newly produced tokens into physical blocks.

        Args:
            sequence_id: owner sequence.
            layer_kv: per-layer (key, value) tensors for the NEW tokens only,
                each shaped (num_new_tokens, num_heads, head_dim). All layers
                must agree on num_new_tokens.

        Grows the sequence's block allocation as needed, writes the KV into the
        correct physical slots, and advances the sequence length.

        Raises PagedKVCacheError on use-after-free or exhaustion.
        """
        if len(layer_kv) != self.num_layers:
            raise PagedKVCacheError(
                f"expected {self.num_layers} layers, got {len(layer_kv)}"
            )
        num_new = layer_kv[0][0].shape[0]
        with self._lock:
            if sequence_id not in self._block_tables:
                # Never allocated, or freed (use-after-free)
                raise PagedKVCacheError(
                    f"sequence {sequence_id!r} has no allocation "
                    f"(freed or never allocated)"
                )
            start = self._seq_lengths.get(sequence_id, 0)
            new_len = start + num_new
            self.ensure_capacity(sequence_id, new_len)
            table = self._block_tables[sequence_id]

            for layer, (k, v) in enumerate(layer_kv):
                if k.shape[0] != num_new or v.shape[0] != num_new:
                    raise PagedKVCacheError("inconsistent num_new_tokens across layers")
                for i in range(num_new):
                    block_id, slot = self._physical_index(table, start + i)
                    self._k_blocks[layer][block_id, slot] = k[i].to(self.dtype)
                    self._v_blocks[layer][block_id, slot] = v[i].to(self.dtype)

            self._seq_lengths[sequence_id] = new_len

    def gather(
        self, sequence_id: str
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Reconstruct a contiguous per-layer (key, value) view for a sequence.

        Returns per-layer tensors shaped (num_heads, seq_len, head_dim), gathered
        from the sequence's physical blocks — this is the contiguous bridge that
        feeds stock HF attention.

        Raises PagedKVCacheError on use-after-free.
        """
        with self._lock:
            if sequence_id not in self._block_tables:
                raise PagedKVCacheError(
                    f"sequence {sequence_id!r} has no allocation "
                    f"(freed or never allocated)"
                )
            table = self._block_tables[sequence_id]
            seq_len = self._seq_lengths.get(sequence_id, 0)
            out: list[tuple[torch.Tensor, torch.Tensor]] = []
            for layer in range(self.num_layers):
                if seq_len == 0:
                    k = torch.zeros(
                        (self.num_heads, 0, self.head_dim),
                        dtype=self.dtype, device=self.device,
                    )
                    v = torch.zeros_like(k)
                    out.append((k, v))
                    continue
                # Collect the physical slots holding real tokens.
                ks = []
                vs = []
                for pos in range(seq_len):
                    block_id, slot = self._physical_index(table, pos)
                    ks.append(self._k_blocks[layer][block_id, slot])  # (heads, dim)
                    vs.append(self._v_blocks[layer][block_id, slot])
                # Stack -> (seq, heads, dim) then permute -> (heads, seq, dim)
                k = torch.stack(ks, dim=0).permute(1, 0, 2).contiguous()
                v = torch.stack(vs, dim=0).permute(1, 0, 2).contiguous()
                out.append((k, v))
            return out
