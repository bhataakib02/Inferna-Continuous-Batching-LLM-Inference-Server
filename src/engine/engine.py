"""Inference engine: model loading and forward pass orchestration.

Supports both Phase 1 (single-request generate_complete) and Phase 3+
(batched prefill/decode_step for continuous batching).
"""

from __future__ import annotations

import time
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..scheduler.request import Sequence
from .sampling import sample_token


class InferenceEngine:
    """Loads and serves a causal language model for single-request or batched inference."""

    def __init__(self, model_path: str, quantization: Literal["fp16", "int8", "int4"] = "fp16") -> None:
        self.model_path = model_path
        self.quantization = quantization
        self.model = None
        self.tokenizer = None
        self.load_time_s: float = 0.0
        self.memory_footprint_mb: float = 0.0
        self._loaded = False
        self._device = None

        # Per-sequence KV cache storage (simplified paged attention for Phase 3)
        # Maps sequence_id -> past_key_values (tuple of layer tuples)
        self._kv_cache: dict[str, tuple] = {}

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self):
        if self._device is None and self.model is not None:
            self._device = next(self.model.parameters()).device
        return self._device

    def load(self) -> None:
        """Loads model + tokenizer. Records and exposes load_time_s and
        memory_footprint_mb for reporting."""
        start = time.perf_counter()

        # Determine dtype and loading kwargs based on quantization setting
        load_kwargs: dict = {"trust_remote_code": True}

        # Use device_map="auto" only when accelerate is available (GPU environments)
        try:
            import accelerate  # noqa: F401
            load_kwargs["device_map"] = "auto"
        except ImportError:
            pass  # CPU-only: let PyTorch handle device placement

        if self.quantization == "fp16":
            if torch.cuda.is_available():
                load_kwargs["torch_dtype"] = torch.float16
            # On CPU, fp16 may not be well supported — use float32
        elif self.quantization == "int8":
            load_kwargs["load_in_8bit"] = True
            load_kwargs["device_map"] = "auto"  # Required for quantization
        elif self.quantization == "int4":
            load_kwargs["load_in_4bit"] = True
            load_kwargs["device_map"] = "auto"  # Required for quantization

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, **load_kwargs
        )
        self.model.eval()

        self.load_time_s = time.perf_counter() - start
        # Estimate memory footprint
        if hasattr(self.model, "get_memory_footprint"):
            self.memory_footprint_mb = self.model.get_memory_footprint() / (1024 * 1024)
        self._loaded = True

    def tokenize(self, text: str) -> list[int]:
        """Tokenizes text and returns token IDs."""
        assert self.tokenizer is not None, "Engine not loaded. Call load() first."
        return self.tokenizer.encode(text, add_special_tokens=True)

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Decodes token IDs back to text."""
        assert self.tokenizer is not None, "Engine not loaded. Call load() first."
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    # ─── Phase 1: Single-request generation ────────────────────────────────────

    def generate_complete(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> tuple[str, int, int, str]:
        """Generates a complete response for a single prompt (Phase 1 MVP).

        Returns:
            Tuple of (generated_text, prompt_token_count, completion_token_count, finish_reason).
        """
        assert self.model is not None and self.tokenizer is not None, "Engine not loaded."

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        device = self.device
        input_ids = input_ids.to(device)
        prompt_token_count = input_ids.shape[1]

        generated_ids: list[int] = []
        finish_reason = "length"
        past_key_values = None

        with torch.no_grad():
            for _ in range(max_tokens):
                if past_key_values is None:
                    # First pass: prefill with full prompt
                    outputs = self.model(input_ids, use_cache=True)
                else:
                    # Subsequent passes: only feed the last generated token
                    last_token = torch.tensor([[generated_ids[-1]]], device=device)
                    outputs = self.model(last_token, past_key_values=past_key_values, use_cache=True)

                past_key_values = outputs.past_key_values
                next_token_logits = outputs.logits[0, -1, :]

                # Sample the next token
                next_token_id = sample_token(next_token_logits, temperature, top_p)

                # Check for EOS
                if next_token_id == self.tokenizer.eos_token_id:
                    finish_reason = "eos"
                    break

                generated_ids.append(next_token_id)

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return generated_text, prompt_token_count, len(generated_ids), finish_reason

    # ─── Phase 3: Batched prefill and decode ───────────────────────────────────

    def prefill(self, sequences: list[Sequence]) -> None:
        """Runs a forward pass over prompt tokens for newly admitted sequences;
        stores resulting KV cache entries for subsequent decode steps.

        Each sequence is prefilled independently (no cross-sequence attention).
        The KV cache is stored per-sequence for use in decode_step().
        """
        assert self.model is not None and self.tokenizer is not None, "Engine not loaded."

        with torch.no_grad():
            for seq in sequences:
                input_ids = torch.tensor([seq.prompt_tokens], device=self.device)
                outputs = self.model(input_ids, use_cache=True)
                # Store the KV cache for this sequence
                self._kv_cache[seq.id] = outputs.past_key_values

    def decode_step(self, sequences: list[Sequence]) -> dict[str, int]:
        """Runs one forward pass producing the next token for each active sequence.

        Each sequence is decoded independently using its stored KV cache.
        Returns {sequence_id: next_token_id}. Applies sampling per sequence
        using each sequence's own SamplingParams.

        Args:
            sequences: List of active sequences in DECODING state.

        Returns:
            Mapping of sequence_id to the next sampled token ID.
        """
        assert self.model is not None, "Engine not loaded."

        results: dict[str, int] = {}

        with torch.no_grad():
            for seq in sequences:
                # Get the last token to feed (either last generated or last prompt token)
                if seq.generated_tokens:
                    last_token_id = seq.generated_tokens[-1]
                else:
                    last_token_id = seq.prompt_tokens[-1]

                last_token = torch.tensor([[last_token_id]], device=self.device)
                past_kv = self._kv_cache.get(seq.id)

                if past_kv is None:
                    # Shouldn't happen if prefill was called, but handle gracefully
                    input_ids = torch.tensor([seq.prompt_tokens + seq.generated_tokens], device=self.device)
                    outputs = self.model(input_ids, use_cache=True)
                else:
                    outputs = self.model(last_token, past_key_values=past_kv, use_cache=True)

                # Update stored KV cache
                self._kv_cache[seq.id] = outputs.past_key_values

                # Get logits and sample
                next_token_logits = outputs.logits[0, -1, :]
                next_token_id = sample_token(
                    next_token_logits,
                    seq.sampling_params.temperature,
                    seq.sampling_params.top_p,
                )
                results[seq.id] = next_token_id

        return results

    def evict_kv_cache(self, sequence_id: str) -> None:
        """Removes the stored KV cache for a completed/evicted sequence."""
        self._kv_cache.pop(sequence_id, None)

    def clear_kv_caches(self) -> None:
        """Clears all stored KV caches."""
        self._kv_cache.clear()
