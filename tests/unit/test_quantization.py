"""Unit tests for quantization module — testable parts without real model weights."""

import math
from unittest.mock import MagicMock, patch

import pytest
import torch


class TestQuantizationHelpers:
    def test_load_quantized_model_int8_kwargs(self):
        """load_quantized_model passes correct kwargs for int8."""
        from src.engine.quantization import load_quantized_model

        with patch("src.engine.quantization.AutoModelForCausalLM") as mock_model_cls, \
             patch("src.engine.quantization.AutoTokenizer") as mock_tok_cls:
            mock_model = MagicMock()
            mock_model.get_memory_footprint.return_value = 1024 * 1024 * 100
            mock_model_cls.from_pretrained.return_value = mock_model
            mock_tok = MagicMock()
            mock_tok.pad_token = None
            mock_tok.eos_token = "<eos>"
            mock_tok_cls.from_pretrained.return_value = mock_tok

            model, tokenizer, load_time, memory = load_quantized_model("test-model", "int8")

            # Verify int8 flag was passed
            call_kwargs = mock_model_cls.from_pretrained.call_args[1]
            assert call_kwargs["load_in_8bit"] is True
            assert "load_in_4bit" not in call_kwargs
            assert memory == pytest.approx(100.0, rel=0.01)

    def test_load_quantized_model_int4_kwargs(self):
        """load_quantized_model passes correct kwargs for int4."""
        from src.engine.quantization import load_quantized_model

        with patch("src.engine.quantization.AutoModelForCausalLM") as mock_model_cls, \
             patch("src.engine.quantization.AutoTokenizer") as mock_tok_cls:
            mock_model = MagicMock()
            mock_model.get_memory_footprint.return_value = 1024 * 1024 * 50
            mock_model_cls.from_pretrained.return_value = mock_model
            mock_tok = MagicMock()
            mock_tok.pad_token = "pad"
            mock_tok_cls.from_pretrained.return_value = mock_tok

            model, tokenizer, load_time, memory = load_quantized_model("test-model", "int4")

            call_kwargs = mock_model_cls.from_pretrained.call_args[1]
            assert call_kwargs["load_in_4bit"] is True
            assert call_kwargs["bnb_4bit_quant_type"] == "nf4"
            assert memory == pytest.approx(50.0, rel=0.01)

    def test_evaluate_perplexity_empty_eval_set(self):
        """Perplexity on empty eval set returns inf."""
        from src.engine.quantization import evaluate_perplexity

        model = MagicMock()
        tokenizer = MagicMock()
        result = evaluate_perplexity(model, tokenizer, [])
        assert result == float("inf")

    def test_evaluate_perplexity_computes_value(self):
        """Perplexity computation produces a finite positive value."""
        from src.engine.quantization import evaluate_perplexity

        # Mock model that returns a fixed loss
        model = MagicMock()
        model.parameters.return_value = iter([torch.zeros(1)])  # device detection

        outputs = MagicMock()
        outputs.loss = torch.tensor(2.0)  # NLL per token
        model.return_value = outputs

        tokenizer = MagicMock()
        # Simulate tokenization returning an object with input_ids attribute
        tok_output = MagicMock()
        tok_output.input_ids = torch.randint(0, 100, (1, 10))
        tokenizer.return_value = tok_output

        result = evaluate_perplexity(model, tokenizer, ["test text here"])
        # exp(2.0) ≈ 7.389
        assert math.isfinite(result)
        assert result > 0
