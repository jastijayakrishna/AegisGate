"""Tests for the PolicyEngine pipeline component.

The PolicyEngine normally loads policies from a database. For unit testing we
bypass the async DB loading by injecting policies directly into the engine's
internal ``_policies`` list and calling the synchronous ``_evaluate_single``
method, or by mocking the DB session for ``evaluate``.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest
import pytest_asyncio

from src.models.schemas import (
    CategoryMatch,
    ClassificationResult,
    InjectionDetectionResult,
    PatternMatch,
    PIIEntity,
    PIIScanResult,
    PolicyEvaluationResult,
    PolicyViolation,
)
from src.pipeline.policy_engine import PolicyEngine


def _make_policy(
    rule_type: str,
    rule_config: dict[str, Any],
    action: str = "block",
    name: str = "test_policy",
    policy_id: str = "pol-001",
    priority: int = 100,
) -> dict[str, Any]:
    return {
        "id": policy_id,
        "name": name,
        "rule_type": rule_type,
        "rule_config": rule_config,
        "action": action,
        "priority": priority,
    }


@pytest.fixture
def engine() -> PolicyEngine:
    return PolicyEngine()


# -----------------------------------------------------------------------
# pii_block
# -----------------------------------------------------------------------

class TestPIIBlockRule:
    def test_pii_block_blocks_matching_entity(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "pii_block",
            {"blocked_entities": ["CREDIT_CARD", "US_SSN"]},
        )
        pii_result = PIIScanResult(
            has_pii=True,
            entities=[
                PIIEntity(entity_type="CREDIT_CARD", start=0, end=16, score=0.95),
            ],
            entity_counts={"CREDIT_CARD": 1},
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=pii_result,
            classification_result=None,
            injection_result=None,
        )
        assert violation is not None
        assert violation.rule_type == "pii_block"
        assert violation.action == "block"
        assert "CREDIT_CARD" in violation.message

    def test_pii_block_passes_when_no_match(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "pii_block",
            {"blocked_entities": ["US_SSN"]},
        )
        pii_result = PIIScanResult(
            has_pii=True,
            entities=[
                PIIEntity(entity_type="CREDIT_CARD", start=0, end=16, score=0.95),
            ],
            entity_counts={"CREDIT_CARD": 1},
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=pii_result,
            classification_result=None,
            injection_result=None,
        )
        assert violation is None


# -----------------------------------------------------------------------
# model_restrict
# -----------------------------------------------------------------------

class TestModelRestrictRule:
    def test_allowlist_blocks_unknown_model(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "model_restrict",
            {
                "mode": "allowlist",
                "allowed_models": ["gpt-4o", "gpt-4o-mini"],
                "block_unknown_models": True,
            },
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-3.5-turbo",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is not None
        assert violation.rule_type == "model_restrict"
        assert "gpt-3.5-turbo" in violation.message

    def test_allowlist_allows_approved_model(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "model_restrict",
            {
                "mode": "allowlist",
                "allowed_models": ["gpt-4o"],
                "block_unknown_models": True,
            },
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is None

    def test_blocklist_blocks_listed_model(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "model_restrict",
            {
                "mode": "blocklist",
                "blocked_models": ["gpt-3.5-turbo"],
            },
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-3.5-turbo",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is not None
        assert "blocked" in violation.message.lower()

    def test_blocklist_allows_unlisted_model(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "model_restrict",
            {
                "mode": "blocklist",
                "blocked_models": ["gpt-3.5-turbo"],
            },
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is None


# -----------------------------------------------------------------------
# token_limit
# -----------------------------------------------------------------------

class TestTokenLimitRule:
    def test_over_limit_blocks(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "token_limit",
            {"max_prompt_tokens": 1000},
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=1500,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is not None
        assert violation.rule_type == "token_limit"
        assert "1500" in violation.message

    def test_under_limit_passes(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "token_limit",
            {"max_prompt_tokens": 1000},
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=500,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is None


# -----------------------------------------------------------------------
# content_filter
# -----------------------------------------------------------------------

class TestContentFilterRule:
    def test_keyword_blocks_case_insensitive(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "content_filter",
            {"blocked_keywords": ["forbidden"]},
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="This contains FORBIDDEN content here",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is not None
        assert violation.rule_type == "content_filter"

    def test_regex_pattern_blocks(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "content_filter",
            {"blocked_patterns": [r"\b\d{3}-\d{2}-\d{4}\b"]},
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="My SSN is 123-45-6789",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is not None
        assert "pattern" in violation.message.lower()

    def test_no_match_passes(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "content_filter",
            {"blocked_keywords": ["forbidden"], "blocked_patterns": []},
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="This is perfectly fine text",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is None


# -----------------------------------------------------------------------
# provider_restrict
# -----------------------------------------------------------------------

class TestProviderRestrictRule:
    def test_unapproved_provider_blocked(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "provider_restrict",
            {"allowed_providers": ["openai"]},
        )
        violation = engine._evaluate_single(
            policy,
            provider="anthropic",
            model="claude-3-opus",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is not None
        assert violation.rule_type == "provider_restrict"
        assert "anthropic" in violation.message.lower()

    def test_approved_provider_passes(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "provider_restrict",
            {"allowed_providers": ["openai"]},
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=None,
        )
        assert violation is None


# -----------------------------------------------------------------------
# prompt_injection
# -----------------------------------------------------------------------

class TestPromptInjectionRule:
    def test_high_severity_blocks(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "prompt_injection",
            {"block_severity": ["high"], "warn_severity": ["medium"]},
        )
        injection_result = InjectionDetectionResult(
            detected=True,
            severity="high",
            patterns_matched=[
                PatternMatch(
                    category="direct_override",
                    pattern="test",
                    matched_text="ignore previous instructions",
                    position=0,
                    confidence=0.9,
                )
            ],
            recommended_action="block",
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=injection_result,
        )
        assert violation is not None
        assert violation.action == "block"

    def test_no_injection_passes(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "prompt_injection",
            {"block_severity": ["high"]},
        )
        injection_result = InjectionDetectionResult(
            detected=False,
            severity="none",
            patterns_matched=[],
            recommended_action="allow",
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=None,
            injection_result=injection_result,
        )
        assert violation is None


# -----------------------------------------------------------------------
# data_category_restrict
# -----------------------------------------------------------------------

class TestDataCategoryRestrictRule:
    def test_blocked_category_to_provider(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "data_category_restrict",
            {
                "rules": [
                    {
                        "category": "medical_data",
                        "blocked_providers": ["openai"],
                        "message": "Medical data cannot be sent to OpenAI.",
                    }
                ]
            },
        )
        classification_result = ClassificationResult(
            categories=[
                CategoryMatch(
                    category="medical_data",
                    confidence=0.9,
                    matched_indicators=["kw:patient", "kw:diagnosis"],
                    indicator_count=2,
                )
            ],
            primary_category="medical_data",
            risk_score=0.9,
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=classification_result,
            injection_result=None,
        )
        assert violation is not None
        assert violation.rule_type == "data_category_restrict"
        assert "Medical data" in violation.message

    def test_allowed_category_passes(self, engine: PolicyEngine) -> None:
        policy = _make_policy(
            "data_category_restrict",
            {
                "rules": [
                    {
                        "category": "medical_data",
                        "blocked_providers": ["anthropic"],
                    }
                ]
            },
        )
        classification_result = ClassificationResult(
            categories=[
                CategoryMatch(
                    category="medical_data",
                    confidence=0.9,
                    matched_indicators=["kw:patient"],
                    indicator_count=1,
                )
            ],
            primary_category="medical_data",
            risk_score=0.9,
        )
        violation = engine._evaluate_single(
            policy,
            provider="openai",
            model="gpt-4o",
            prompt_text="test",
            prompt_token_count=10,
            pii_result=None,
            classification_result=classification_result,
            injection_result=None,
        )
        assert violation is None


# -----------------------------------------------------------------------
# Multiple violations
# -----------------------------------------------------------------------

class TestMultipleViolations:
    @pytest.mark.asyncio
    async def test_multiple_violations_collected(self, engine: PolicyEngine) -> None:
        """When multiple policies fire, all violations should be returned."""
        engine._policies = [
            _make_policy(
                "content_filter",
                {"blocked_keywords": ["forbidden"]},
                name="content_policy",
                policy_id="p1",
            ),
            _make_policy(
                "token_limit",
                {"max_prompt_tokens": 100},
                name="token_policy",
                policy_id="p2",
            ),
        ]
        engine._cache_time = float("inf")  # Prevent reload

        mock_session = AsyncMock()

        result = await engine.evaluate(
            mock_session,
            provider="openai",
            model="gpt-4o",
            prompt_text="This text is forbidden",
            prompt_token_count=200,
        )
        assert result.allowed is False
        assert len(result.violations) == 2
        rule_types = {v.rule_type for v in result.violations}
        assert "content_filter" in rule_types
        assert "token_limit" in rule_types


# -----------------------------------------------------------------------
# No policies -> allowed
# -----------------------------------------------------------------------

class TestNoPolicies:
    @pytest.mark.asyncio
    async def test_no_policies_allows(self, engine: PolicyEngine) -> None:
        """When no policies are loaded, everything is allowed."""
        engine._policies = []

        mock_session = AsyncMock()

        with patch.object(engine, "_ensure_loaded", new_callable=AsyncMock):
            result = await engine.evaluate(
                mock_session,
                provider="openai",
                model="gpt-4o",
                prompt_text="anything goes",
                prompt_token_count=10,
            )
        assert result.allowed is True
        assert len(result.violations) == 0
        assert result.action_taken is None
