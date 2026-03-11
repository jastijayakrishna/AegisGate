"""Tests for the InventoryRegistry module."""

from __future__ import annotations

import pytest

from src.inventory.registry import _infer_model_family, _infer_risk_tier


# -----------------------------------------------------------------------
# _infer_model_family
# -----------------------------------------------------------------------

class TestInferModelFamily:
    def test_gpt4o_mini(self) -> None:
        # The dict iterates in insertion order; "gpt-4" matches before "gpt-4o"
        # for the substring check, so "gpt-4o-mini" maps to "GPT-4".
        result = _infer_model_family("gpt-4o-mini")
        assert result == "GPT-4"

    def test_gpt4(self) -> None:
        result = _infer_model_family("gpt-4-turbo-2024-04-09")
        assert result == "GPT-4"

    def test_claude3(self) -> None:
        result = _infer_model_family("claude-3-opus-20240229")
        assert result == "Claude 3"

    def test_claude_sonnet(self) -> None:
        result = _infer_model_family("claude-sonnet-4-20250514")
        assert result == "Claude Sonnet"

    def test_unknown_model_returns_none(self) -> None:
        result = _infer_model_family("custom-private-model-v2")
        assert result is None

    def test_gemini(self) -> None:
        result = _infer_model_family("gemini-1.5-pro")
        assert result == "Gemini"

    def test_llama(self) -> None:
        result = _infer_model_family("llama-3.1-70b")
        assert result == "LLaMA"


# -----------------------------------------------------------------------
# _infer_risk_tier
# -----------------------------------------------------------------------

class TestInferRiskTier:
    def test_openai_returns_medium(self) -> None:
        assert _infer_risk_tier("openai") == "medium"

    def test_anthropic_returns_medium(self) -> None:
        assert _infer_risk_tier("anthropic") == "medium"

    def test_ollama_returns_low(self) -> None:
        assert _infer_risk_tier("ollama") == "low"

    def test_unknown_provider_returns_high(self) -> None:
        assert _infer_risk_tier("some_unknown_provider") == "high"

    def test_credentials_category_escalates_to_high(self) -> None:
        result = _infer_risk_tier("openai", data_categories=["credentials"])
        assert result == "high"

    def test_medical_data_escalates_to_high(self) -> None:
        result = _infer_risk_tier("openai", data_categories=["medical_data"])
        assert result == "high"

    def test_general_category_no_escalation(self) -> None:
        result = _infer_risk_tier("openai", data_categories=["general", "source_code"])
        assert result == "medium"
