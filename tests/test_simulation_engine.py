"""Tests for the policy simulation engine."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.simulation.engine import PolicySimulationEngine


def _make_interaction(**overrides):
    """Create a mock Interaction with sensible defaults."""
    defaults = {
        "id": "int-001",
        "provider": "openai",
        "model": "gpt-4o",
        "prompt_token_count": 100,
        "pii_detected": False,
        "pii_types_found": None,
        "pii_action_taken": None,
        "prompt_categories": None,
        "prompt_risk_score": None,
        "injection_detected": False,
        "injection_patterns": None,
        "injection_action_taken": None,
        "risk_classification": "low",
        "timestamp": "2026-01-01T00:00:00",
    }
    defaults.update(overrides)
    mock = MagicMock()
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


class TestEvaluateInteraction:
    def setup_method(self):
        self.engine = PolicySimulationEngine()

    def test_model_restrict_blocks_unapproved(self):
        """Model restrict policy blocks a model not in the allowlist."""
        policy = {
            "id": "p1", "name": "Allow GPT-4 only",
            "rule_type": "model_restrict",
            "rule_config": {"allowed_models": ["gpt-4"], "mode": "allowlist"},
            "action": "block", "priority": 100,
        }
        interaction = _make_interaction(model="gpt-3.5-turbo")
        result = self.engine._evaluate_interaction(policy, interaction)
        assert result is not None
        assert result.action == "block"

    def test_model_restrict_allows_approved(self):
        """Model restrict policy allows a model in the allowlist."""
        policy = {
            "id": "p1", "name": "Allow GPT-4 only",
            "rule_type": "model_restrict",
            "rule_config": {"allowed_models": ["gpt-4o"], "mode": "allowlist"},
            "action": "block", "priority": 100,
        }
        interaction = _make_interaction(model="gpt-4o")
        result = self.engine._evaluate_interaction(policy, interaction)
        assert result is None

    def test_pii_block_detects_credit_card(self):
        """PII block policy triggers for CREDIT_CARD."""
        policy = {
            "id": "p2", "name": "Block credit cards",
            "rule_type": "pii_block",
            "rule_config": {"blocked_entities": ["CREDIT_CARD"]},
            "action": "block", "priority": 100,
        }
        interaction = _make_interaction(
            pii_detected=True,
            pii_types_found=["CREDIT_CARD", "PERSON"],
            pii_action_taken="blocked",
        )
        result = self.engine._evaluate_interaction(policy, interaction)
        assert result is not None
        assert "CREDIT_CARD" in result.message

    def test_token_limit_violation(self):
        """Token limit policy triggers when count exceeds limit."""
        policy = {
            "id": "p3", "name": "Limit tokens",
            "rule_type": "token_limit",
            "rule_config": {"max_prompt_tokens": 50},
            "action": "block", "priority": 100,
        }
        interaction = _make_interaction(prompt_token_count=5000)
        result = self.engine._evaluate_interaction(policy, interaction)
        assert result is not None

    def test_content_filter_returns_none_for_empty_text(self):
        """Content filter cannot evaluate historical data (no raw text stored)."""
        policy = {
            "id": "p4", "name": "Block SQL",
            "rule_type": "content_filter",
            "rule_config": {"keywords": ["DROP TABLE"]},
            "action": "block", "priority": 100,
        }
        interaction = _make_interaction()
        result = self.engine._evaluate_interaction(policy, interaction)
        # content_filter evaluates against empty string, won't match
        assert result is None

    def test_no_violation_returns_none(self):
        """Clean interaction with permissive policy returns None."""
        policy = {
            "id": "p5", "name": "Block PII",
            "rule_type": "pii_block",
            "rule_config": {"blocked_entities": ["US_SSN"]},
            "action": "block", "priority": 100,
        }
        interaction = _make_interaction(pii_detected=False)
        result = self.engine._evaluate_interaction(policy, interaction)
        assert result is None
