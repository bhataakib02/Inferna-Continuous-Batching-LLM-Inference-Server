"""Inference engine: model loading and forward pass orchestration.

Provides:
  * Phase 1 single-request ``generate_complete`` (kept for the simple path).
  * TRUE batched execution: ``prefill`` and ``decode_step`` run ONE model
    forward pass over N sequences using padded batched tensors and a combined
    attention mask, then split per-sequence logits and sample independently.
  * Real physical KV storage via ``PagedKVCache``: after each forward pass the
    newly produced KV tensors are written into physical blocks owned by each
    sequence; before each pass, per-sequence contiguous KV is gathered from
    those blocks and assembled (with left padding) into a batched cache.

See docs/architecture.md for the exact scope of the paging bridge (physical
blocks + contiguous gather, NOT in-kernel paged attention).
"""

from __future__ import annotations

import os
import time
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from ..kv_cache.paged_cache import PagedKVCache
from ..scheduler.request import Sequence
from .sampling import sample_token

# Disable TensorFlow import path inside transformers (avoids protobuf clash and
# is unnecessary for a torch-only inference server).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


class InferenceEngine:
    """Loads and serves a causal LM with true batched prefill/decode."""

    def __init__(
        self,
        model_path: str,
        quantization: Literal["fp16", "int8", "int4"] = "fp16",
    ) -> None:
        self.model_path = model_path
        self.quantization = quantization
        self.model = None
        self.tokenizer = None
        self.load_time_s: float = 0.0
        self.memory_footprint_mb: float = 0.0
        self._loaded = False
        self._device = None

        # Physical paged KV store; created on load() once model dims are known.
        self.paged_cache: PagedKVCache | None = None
        # Config for the paged cache (overridable via env for the server).
        self._kv_num_blocks = int(os.environ.get("TOTAL_KV_PAGES", "1024"))
        self._kv_block_size = int(os.environ.get("BLOCK_SIZE", "16"))

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self):
        if self._device is None and self.model is not None:
            self._device = next(self.model.parameters()).device
        return self._device

    # ── Model dimension helpers ────────────────────────────────────────────────

    def _model_dims(self) -> tuple[int, int, int]:
        """Return (num_layers, num_kv_heads, head_dim) for the loaded model."""
        cfg = self.model.config
        num_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer")
        hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd")
        n_heads = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head")
        # KV heads (GQA) — fall back to attention heads.
        n_kv_heads = getattr(cfg, "num_key_value_heads", None) or n_heads
        head_dim = getattr(cfg, "head_dim", None) or (hidden // n_heads)
        return int(num_layers), int(n_kv_heads), int(head_dim)

    def load(self) -> None:
        start = time.perf_counter()
        load_kwargs: dict = {"trust_remote_code": True}

        try:
            import accelerate  # noqa: F401
            load_kwargs["device_map"] = "auto"
        except ImportError:
            pass

        if self.quantization == "fp16":
            if torch.cuda.is_available():
                load_kwargs["dtype"] = torch.float16
        elif self.quantization == "int8":
            load_kwargs["load_in_8bit"] = True
            load_kwargs["device_map"] = "auto"
        elif self.quantization == "int4":
            load_kwargs["load_in_4bit"] = True
            load_kwargs["device_map"] = "auto"

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Left padding is required so the last real token is always at index -1,
        # which is what batched decode relies on for next-token logits.
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, **load_kwargs
        )
        self.model.eval()

        self.load_time_s = time.perf_counter() - start
        if hasattr(self.model, "get_memory_footprint"):
            self.memory_footprint_mb = self.model.get_memory_footprint() / (1024 * 1024)

        # Build the physical paged KV store now that dims are known.
        num_layers, n_kv_heads, head_dim = self._model_dims()
        kv_dtype = next(self.model.parameters()).dtype
        self.paged_cache = PagedKVCache(
            num_layers=num_layers,
            num_blocks=self._kv_num_blocks,
            block_size=self._kv_block_size,
            num_heads=n_kv_heads,
            head_dim=head_dim,
            dtype=kv_dtype,
            device=self.device,
        )
        self._loaded = True

    def tokenize(self, text: str) -> list[int]:
        assert self.tokenizer is not None, "Engine not loaded. Call load() first."
        return self.tokenizer.encode(text, add_special_tokens=True)

    def decode_tokens(self, token_ids: list[int]) -> str:
        assert self.tokenizer is not None, "Engine not loaded. Call load() first."
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    # ── Phase 1: single-request generation (simple path) ───────────────────────

    def generate_complete(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> tuple[str, int, int, str]:
        assert self.model is not None and self.tokenizer is not None, "Engine not loaded."

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        prompt_token_count = input_ids.shape[1]
        generated_ids: list[int] = []
        finish_reason = "length"
        past_key_values = None

        with torch.no_grad():
            for _ in range(max_tokens):
                if past_key_values is None:
                    outputs = self.model(input_ids, use_cache=True)
                else:
                    last_token = torch.tensor([[generated_ids[-1]]], device=self.device)
                    outputs = self.model(
                        last_token, past_key_values=past_key_values, use_cache=True
                    )
                past_key_values = outputs.past_key_values
                next_token_logits = outputs.logits[0, -1, :]
                next_token_id = sample_token(next_token_logits, temperature, top_p)
                if next_token_id == self.tokenizer.eos_token_id:
                    finish_reason = "eos"
                    break
                generated_ids.append(next_token_id)

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return generated_text, prompt_token_count, len(generated_ids), finish_reason

    # ── KV bridge helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _cache_to_layer_list(past) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Normalise a model cache (DynamicCache or legacy tuple) to a per-layer
        list of (key, value) with shape (batch, heads, seq, dim)."""
        if hasattr(past, "to_legacy_cache"):
            legacy = past.to_legacy_cache()
        else:
            legacy = past
        return [(layer[0], layer[1]) for layer in legacy]

    def _store_new_kv(
        self,
        seq_id: str,
        past,
        batch_row: int,
        start: int,
        length: int,
    ) -> None:
        """Write the KV produced for tokens [start:start+length] of one batch row
        into that sequence's physical blocks."""
        assert self.paged_cache is not None
        layers = self._cache_to_layer_list(past)
        per_layer_new: list[tuple[torch.Tensor, torch.Tensor]] = []
        for k, v in layers:
            # k: (batch, heads, seq, dim) -> take this row, the new-token slice,
            # reshape to (num_new, heads, dim)
            k_new = k[batch_row, :, start : start + length, :].permute(1, 0, 2).contiguous()
            v_new = v[batch_row, :, start : start + length, :].permute(1, 0, 2).contiguous()
            per_layer_new.append((k_new, v_new))
        self.paged_cache.append(seq_id, per_layer_new)

    def _assemble_batched_cache(
        self, sequences: list[Sequence], pad_to: int
    ) -> DynamicCache:
        """Gather each sequence's physical KV and assemble a left-padded batched
        DynamicCache of context length ``pad_to`` for a decode forward pass."""
        assert self.paged_cache is not None
        num_layers = self.paged_cache.num_layers
        n_heads = self.paged_cache.num_heads
        head_dim = self.paged_cache.head_dim
        dtype = self.paged_cache.dtype
        device = self.device
        bsz = len(sequences)

        # Per-layer batched (bsz, heads, pad_to, dim) tensors.
        legacy: list[tuple[torch.Tensor, torch.Tensor]] = []
        gathered = [self.paged_cache.gather(seq.id) for seq in sequences]
        for layer in range(num_layers):
            k_batch = torch.zeros((bsz, n_heads, pad_to, head_dim), dtype=dtype, device=device)
            v_batch = torch.zeros((bsz, n_heads, pad_to, head_dim), dtype=dtype, device=device)
            for b, seq in enumerate(sequences):
                k_seq, v_seq = gathered[b][layer]  # (heads, seq_len, dim)
                seq_len = k_seq.shape[1]
                if seq_len > 0:
                    k_batch[b, :, pad_to - seq_len :, :] = k_seq
                    v_batch[b, :, pad_to - seq_len :, :] = v_seq
            legacy.append((k_batch, v_batch))
        return DynamicCache.from_legacy_cache(tuple(legacy))

    # ── TRUE batched prefill ────────────────────────────────────────────────────

    def _run_prefill(self, sequences: list[Sequence]):
        """Build left-padded batched prompt tensors (with explicit position_ids
        so real tokens are positioned 0..len-1 regardless of padding), run ONE
        forward pass, and store each sequence's KV into physical blocks.

        Returns (outputs, prompts, max_len).
        """
        pad_id = self.tokenizer.pad_token_id
        prompts = [seq.prompt_tokens for seq in sequences]
        max_len = max(len(p) for p in prompts)
        bsz = len(prompts)

        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        position_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        for b, p in enumerate(prompts):
            start = max_len - len(p)
            input_ids[b, start:] = torch.tensor(p, dtype=torch.long, device=self.device)
            attn[b, start:] = 1
            # Real tokens get positions 0..len-1; padded positions kept at 0.
            position_ids[b, start:] = torch.arange(len(p), dtype=torch.long, device=self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attn,
                position_ids=position_ids,
                use_cache=True,
            )

        for b, seq in enumerate(sequences):
            plen = len(prompts[b])
            start = max_len - plen
            self._store_new_kv(seq.id, outputs.past_key_values, b, start, plen)
        return outputs, prompts, max_len

    def prefill(self, sequences: list[Sequence]) -> None:
        """Run ONE batched model forward pass over the prompts of all sequences,
        storing each sequence's KV into its physical blocks."""
        assert self.model is not None and self.paged_cache is not None, "Engine not loaded."
        if not sequences:
            return
        self._run_prefill(sequences)

    def prefill_logits(self, sequences: list[Sequence]) -> dict[str, torch.Tensor]:
        """Like ``prefill`` but also returns the last-token logits per sequence,
        so the first generated token can be sampled from the same forward pass."""
        assert self.model is not None and self.paged_cache is not None, "Engine not loaded."
        if not sequences:
            return {}
        outputs, prompts, _ = self._run_prefill(sequences)
        logits: dict[str, torch.Tensor] = {}
        for b, seq in enumerate(sequences):
            logits[seq.id] = outputs.logits[b, -1, :]  # left-padded => last is real
        return logits

    # ── TRUE batched decode ─────────────────────────────────────────────────────

    def decode_step(self, sequences: list[Sequence]) -> dict[str, int]:
        """Run ONE batched forward pass producing the next token for every active
        sequence. Each sequence contributes its own last token and its own KV
        (gathered from physical blocks); logits are split per sequence and
        sampled with that sequence's own sampling params.
        """
        assert self.model is not None and self.paged_cache is not None, "Engine not loaded."
        if not sequences:
            return {}

        # Current context length per sequence == tokens already stored in KV.
        ctx_lens = [self.paged_cache.sequence_length(seq.id) for seq in sequences]
        pad_to = max(ctx_lens)

        # Last token id for each sequence (last generated, else last prompt token).
        last_tokens = []
        for seq in sequences:
            tid = seq.generated_tokens[-1] if seq.generated_tokens else seq.prompt_tokens[-1]
            last_tokens.append(tid)
        input_ids = torch.tensor(last_tokens, dtype=torch.long, device=self.device).unsqueeze(1)

        # attention_mask covers the (left-padded) KV context + the new token.
        bsz = len(sequences)
        attn = torch.zeros((bsz, pad_to + 1), dtype=torch.long, device=self.device)
        # position_ids: the new token's absolute position == its context length.
        position_ids = torch.zeros((bsz, 1), dtype=torch.long, device=self.device)
        for b, ctx in enumerate(ctx_lens):
            attn[b, pad_to - ctx:] = 1  # real context (left-padded) + new token
            position_ids[b, 0] = ctx

        past = self._assemble_batched_cache(sequences, pad_to)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attn,
                position_ids=position_ids,
                past_key_values=past,
                use_cache=True,
            )

        # Append the single new-token KV for each sequence into physical blocks.
        for b, seq in enumerate(sequences):
            self._store_new_kv(seq.id, outputs.past_key_values, b, pad_to, 1)

        results: dict[str, int] = {}
        for b, seq in enumerate(sequences):
            next_logits = outputs.logits[b, -1, :]
            results[seq.id] = sample_token(
                next_logits,
                seq.sampling_params.temperature,
                seq.sampling_params.top_p,
            )
        return results

    # ── Lifecycle ───────────────────────────────────────────────────────────────

    def evict_kv_cache(self, sequence_id: str) -> None:
        """Release a completed/evicted sequence's physical KV blocks."""
        if self.paged_cache is not None:
            self.paged_cache.free(sequence_id)

    def clear_kv_caches(self) -> None:
        if self.paged_cache is not None:
            self.paged_cache.reset()

    # ── LoRA adapters (genuine, PEFT-gated, single active adapter) ──────────────
    #
    # HONEST SCOPE: this supports loading ONE LoRA adapter onto the base model
    # via PEFT and unloading it. It does NOT implement per-request multi-adapter
    # routing inside a single batched forward pass (that requires batched
    # adapter dispatch and is not implemented). Loading requires the ``peft``
    # package; without it, load_adapter raises a clear error rather than
    # pretending to succeed.

    @staticmethod
    def peft_available() -> bool:
        try:
            import peft  # noqa: F401
            return True
        except Exception:
            return False

    def load_adapter(self, name: str, adapter_path: str) -> float:
        """Load a LoRA adapter from ``adapter_path`` onto the base model.

        Returns the load time in milliseconds. Raises RuntimeError if PEFT is
        unavailable or the adapter cannot be loaded — never fakes success.
        """
        if not self.peft_available():
            raise RuntimeError(
                "LoRA loading requires the 'peft' package (pip install peft). "
                "It is not installed in this environment."
            )
        assert self.model is not None, "Engine not loaded."
        from peft import PeftModel

        start = time.perf_counter()
        # If an adapter is already attached, add/activate onto the PeftModel;
        # otherwise wrap the base model.
        if isinstance(self.model, PeftModel):
            self.model.load_adapter(adapter_path, adapter_name=name)
            self.model.set_adapter(name)
        else:
            self.model = PeftModel.from_pretrained(self.model, adapter_path, adapter_name=name)
        self.model.eval()
        self._active_adapter = name
        return (time.perf_counter() - start) * 1000.0

    def unload_adapter(self) -> None:
        """Detach any active LoRA adapter, restoring the base model."""
        try:
            from peft import PeftModel
        except Exception:
            return
        if self.model is not None and isinstance(self.model, PeftModel):
            self.model = self.model.get_base_model()
            self.model.eval()
        self._active_adapter = None

    @property
    def active_adapter(self) -> str | None:
        return getattr(self, "_active_adapter", None)
