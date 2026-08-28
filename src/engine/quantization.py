"""Quantization support — quantized model loading and accuracy evaluation.

Implements FR-13/FR-14: configurable INT8/INT4 quantization via existing
libraries (bitsandbytes for INT8, GPTQ/AWQ for INT4), plus a shared
perplexity evaluation function for accuracy-retention measurement.

Per design.md §4: v1 uses post-training quantization via existing libraries
rather than from-scratch kernels. The original-engineering claim rests on
batching/paging, not quantization math.
"""

from __future__ import annotations

import math
import time
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class QuantizationUnavailableError(RuntimeError):
    """Raised when a quantization mode's hardware/library requirements are unmet."""


def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def bitsandbytes_available() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:
        return False


def check_quantization_support(mode: Literal["fp16", "int8", "int4"]) -> tuple[bool, str]:
    """Return (supported, reason) for a quantization mode in THIS environment.

    - fp16: supported anywhere (falls back to fp32 math on CPU; usable for
      correctness but not representative of GPU fp16 performance).
    - int8/int4: require BOTH a CUDA GPU and the bitsandbytes library. On a
      CPU-only machine these are reported as unsupported with a clear reason.
    """
    if mode == "fp16":
        return True, "fp16 supported (fp32 on CPU)"
    if mode in ("int8", "int4"):
        problems = []
        if not cuda_available():
            problems.append("no CUDA GPU (torch.cuda.is_available() == False)")
        if not bitsandbytes_available():
            problems.append("bitsandbytes not installed")
        if problems:
            return False, f"{mode} requires " + " and ".join(problems)
        return True, f"{mode} supported"
    return False, f"unknown mode {mode!r}"


def require_quantization_support(mode: Literal["fp16", "int8", "int4"]) -> None:
    """Raise QuantizationUnavailableError if the mode can't run here."""
    ok, reason = check_quantization_support(mode)
    if not ok:
        raise QuantizationUnavailableError(
            f"Quantization mode {mode!r} is not available: {reason}. "
            f"INT8/INT4 must be run on a CUDA GPU with bitsandbytes installed "
            f"(pip install bitsandbytes). See docs/BENCHMARKING.md."
        )


def load_quantized_model(
    model_path: str,
    mode: Literal["int8", "int4"],
    device_map: str = "auto",
):
    """Loads a quantized model from the given path.

    Raises QuantizationUnavailableError early (before download) if the
    environment cannot support the requested quantization mode.

    Args:
        model_path: HuggingFace model ID or local path.
        mode: Quantization mode — "int8" (bitsandbytes) or "int4" (bitsandbytes NF4).
        device_map: Device mapping strategy.

    Returns:
        Tuple of (model, tokenizer, load_time_s, memory_mb).
    """
    require_quantization_support(mode)
    start = time.perf_counter()

    load_kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
    }

    if mode == "int8":
        load_kwargs["load_in_8bit"] = True
    elif mode == "int4":
        load_kwargs["load_in_4bit"] = True
        # Use NF4 quantization (recommended for inference quality)
        load_kwargs["bnb_4bit_quant_type"] = "nf4"
        load_kwargs["bnb_4bit_compute_dtype"] = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.eval()

    load_time_s = time.perf_counter() - start
    memory_mb = 0.0
    if hasattr(model, "get_memory_footprint"):
        memory_mb = model.get_memory_footprint() / (1024 * 1024)

    return model, tokenizer, load_time_s, memory_mb


def evaluate_perplexity(
    model,
    tokenizer,
    eval_set: list[str],
    max_length: int = 512,
    stride: int = 256,
) -> float:
    """Computes perplexity of a model on an evaluation set.

    Shared evaluation function used identically across fp16/int8/int4
    so accuracy-retention numbers (design.md §4) are directly comparable.

    Uses a sliding-window approach for sequences longer than max_length.

    Args:
        model: The language model to evaluate.
        tokenizer: Corresponding tokenizer.
        eval_set: List of text strings to evaluate on.
        max_length: Maximum context length per window.
        stride: Stride for the sliding window.

    Returns:
        Perplexity (lower is better). Returns float('inf') on empty eval set.
    """
    if not eval_set:
        return float("inf")

    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0

    with torch.no_grad():
        for text in eval_set:
            encodings = tokenizer(text, return_tensors="pt", truncation=False)
            input_ids = encodings.input_ids.to(device)
            seq_len = input_ids.size(1)

            if seq_len <= 1:
                continue

            # Sliding window evaluation
            prev_end = 0
            for begin in range(0, seq_len, stride):
                end = min(begin + max_length, seq_len)
                target_len = end - prev_end  # Tokens to evaluate this window

                input_chunk = input_ids[:, begin:end]
                target_chunk = input_chunk.clone()
                # Mask out tokens before the stride window (avoid double-counting)
                target_chunk[:, :-target_len] = -100

                outputs = model(input_chunk, labels=target_chunk)
                neg_log_likelihood = outputs.loss * target_len

                total_nll += neg_log_likelihood.item()
                total_tokens += target_len

                prev_end = end
                if end >= seq_len:
                    break

    if total_tokens == 0:
        return float("inf")

    avg_nll = total_nll / total_tokens
    perplexity = math.exp(avg_nll)
    return perplexity


def compare_quantization_modes(
    model_path: str,
    eval_set: list[str],
    modes: list[Literal["fp16", "int8", "int4"]] = ["fp16", "int8", "int4"],
) -> dict[str, dict]:
    """Runs perplexity evaluation across multiple quantization modes.

    Returns a comparison dict for reporting in benchmark results.

    Args:
        model_path: HuggingFace model ID or local path.
        eval_set: Evaluation texts.
        modes: Quantization modes to compare.

    Returns:
        Dict mapping mode -> {"perplexity": float, "memory_mb": float, "load_time_s": float}
    """
    results = {}

    for mode in modes:
        print(f"Evaluating {mode}...")
        if mode == "fp16":
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )
            model.eval()
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            load_time_s = 0.0  # Not timed for fp16 baseline
            memory_mb = 0.0
            if hasattr(model, "get_memory_footprint"):
                memory_mb = model.get_memory_footprint() / (1024 * 1024)
        else:
            model, tokenizer, load_time_s, memory_mb = load_quantized_model(model_path, mode)

        ppl = evaluate_perplexity(model, tokenizer, eval_set)
        results[mode] = {
            "perplexity": round(ppl, 4),
            "memory_mb": round(memory_mb, 1),
            "load_time_s": round(load_time_s, 2),
        }

        # Free memory
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results
