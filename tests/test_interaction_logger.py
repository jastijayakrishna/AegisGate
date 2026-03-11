"""Tests for the InteractionLogger pipeline component."""

from __future__ import annotations

import hashlib

import pytest

from src.models.schemas import (
    InjectionDetectionResult,
    PatternMatch,
    PIIScanResult,
)
from src.pipeline.interaction_logger import _sha256, _compute_risk_classification


# -----------------------------------------------------------------------
# _sha256
# -----------------------------------------------------------------------

class TestSHA256:
    def test_produces_correct_hash(self) -> None:
        value = "hello world"
        expected = hashlib.sha256(value.encode("utf-8")).hexdigest()
        assert _sha256(value) == expected

    def test_empty_string(self) -> None:
        expected = hashlib.sha256(b"").hexdigest()
        assert _sha256("") == expected

    def test_deterministic(self) -> None:
        assert _sha256("test") == _sha256("test")


# -----------------------------------------------------------------------
# _compute_risk_classification
# -----------------------------------------------------------------------

class TestComputeRiskClassification:
    def test_high_severity_injection_returns_critical(self) -> None:
        injection_result = InjectionDetectionResult(
            detected=True,
            severity="high",
            patterns_matched=[
                PatternMatch(
                    category="direct_override",
                    pattern="test",
                    matched_text="ignore",
                    position=0,
                    confidence=0.9,
                )
            ],
            recommended_action="block",
        )
        risk = _compute_risk_classification(
            pii_result=None,
            classification_result=None,
            injection_result=injection_result,
            policy_result=None,
            is_shadow_ai=False,
        )
        assert risk == "critical"

    def test_clean_request_returns_low(self) -> None:
        risk = _compute_risk_classification(
            pii_result=None,
            classification_result=None,
            injection_result=None,
            policy_result=None,
            is_shadow_ai=False,
        )
        assert risk == "low"

    def test_medium_injection_returns_high(self) -> None:
        injection_result = InjectionDetectionResult(
            detected=True,
            severity="medium",
            patterns_matched=[
                PatternMatch(
                    category="system_prompt_extraction",
                    pattern="test",
                    matched_text="reveal",
                    position=0,
                    confidence=0.6,
                )
            ],
            recommended_action="warn",
        )
        risk = _compute_risk_classification(
            pii_result=None,
            classification_result=None,
            injection_result=injection_result,
            policy_result=None,
            is_shadow_ai=False,
        )
        assert risk == "high"

    def test_shadow_ai_returns_medium(self) -> None:
        risk = _compute_risk_classification(
            pii_result=None,
            classification_result=None,
            injection_result=None,
            policy_result=None,
            is_shadow_ai=True,
        )
        assert risk == "medium"

    def test_pii_detected_returns_at_least_medium(self) -> None:
        pii_result = PIIScanResult(
            has_pii=True,
            entities=[],
            entity_counts={"CREDIT_CARD": 1},
        )
        risk = _compute_risk_classification(
            pii_result=pii_result,
            classification_result=None,
            injection_result=None,
            policy_result=None,
            is_shadow_ai=False,
        )
        assert risk in ("medium", "high", "critical")
