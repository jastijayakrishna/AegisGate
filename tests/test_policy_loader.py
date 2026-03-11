"""Tests for YAML policy-as-code loader."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.pipeline.policy_loader import PolicyLoader, PolicySet


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_yaml(content: str) -> Path:
    """Write YAML content to a temp file and return the path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
    f.write(content)
    f.close()
    return Path(f.name)


SAMPLE_POLICY = """
version: "1.0"
rules:
  - name: block-credentials
    priority: 10
    action: block
    reason: "Credentials must never reach external AI."
    match:
      pii_types: [API_KEY, DATABASE_CONNECTION]

  - name: strip-for-analysis
    priority: 50
    action: strip
    reason: "Analysis does not need identifiers."
    match:
      task_intent: [summarize, analyze, translate]

  - name: mask-for-generation
    priority: 50
    action: mask
    match:
      task_intent: [generate, rewrite]

  - name: healthcare-strict
    priority: 30
    action: strip
    match:
      domain: [medical]
      pii_types: [PERSON, US_SSN]

  - name: disabled-rule
    priority: 100
    action: block
    enabled: false
    match:
      pii_types: [PHONE_NUMBER]
"""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPolicyLoader:
    """Test YAML policy loading and parsing."""

    def test_load_valid_yaml(self) -> None:
        path = _write_yaml(SAMPLE_POLICY)
        loader = PolicyLoader()
        policy_set = loader.load(path)

        assert isinstance(policy_set, PolicySet)
        assert len(policy_set.rules) == 5
        assert policy_set.version == "1.0"

    def test_file_not_found(self) -> None:
        loader = PolicyLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/path.yaml")

    def test_active_rules_excludes_disabled(self) -> None:
        path = _write_yaml(SAMPLE_POLICY)
        loader = PolicyLoader()
        policy_set = loader.load(path)

        active = policy_set.active_rules
        names = {r.name for r in active}
        assert "disabled-rule" not in names
        assert len(active) == 4

    def test_rules_sorted_by_priority(self) -> None:
        path = _write_yaml(SAMPLE_POLICY)
        loader = PolicyLoader()
        policy_set = loader.load(path)

        active = policy_set.active_rules
        priorities = [r.priority for r in active]
        assert priorities == sorted(priorities)

    def test_rule_parsing_fields(self) -> None:
        path = _write_yaml(SAMPLE_POLICY)
        loader = PolicyLoader()
        policy_set = loader.load(path)

        cred_rule = next(r for r in policy_set.rules if r.name == "block-credentials")
        assert cred_rule.action == "block"
        assert cred_rule.priority == 10
        assert "API_KEY" in cred_rule.match.pii_types
        assert "DATABASE_CONNECTION" in cred_rule.match.pii_types
        assert cred_rule.reason == "Credentials must never reach external AI."


class TestPolicyEvaluation:
    """Test policy rule matching and evaluation."""

    @pytest.fixture
    def policy_set(self) -> PolicySet:
        path = _write_yaml(SAMPLE_POLICY)
        loader = PolicyLoader()
        return loader.load(path)

    @pytest.fixture
    def loader(self) -> PolicyLoader:
        return PolicyLoader()

    def test_credentials_blocked(self, loader: PolicyLoader, policy_set: PolicySet) -> None:
        result = loader.evaluate(policy_set, pii_types=["API_KEY"])
        assert result.action == "block"
        assert result.matched_rule is not None
        assert result.matched_rule.name == "block-credentials"

    def test_analysis_stripped(self, loader: PolicyLoader, policy_set: PolicySet) -> None:
        result = loader.evaluate(policy_set, task_intent="summarize")
        assert result.action == "strip"

    def test_generation_masked(self, loader: PolicyLoader, policy_set: PolicySet) -> None:
        result = loader.evaluate(policy_set, task_intent="generate")
        assert result.action == "mask"

    def test_healthcare_strict(self, loader: PolicyLoader, policy_set: PolicySet) -> None:
        result = loader.evaluate(
            policy_set,
            pii_types=["PERSON", "US_SSN"],
            domain="medical",
        )
        # Healthcare strict (priority 30) beats strip-for-analysis (priority 50)
        # but both are "strip", so action is strip regardless
        assert result.action in ("strip", "block")

    def test_no_match_allows(self, loader: PolicyLoader, policy_set: PolicySet) -> None:
        result = loader.evaluate(policy_set, task_intent="unknown_intent")
        assert result.action == "allow"
        assert result.matched_rule is None

    def test_credential_priority_over_analysis(self, loader: PolicyLoader, policy_set: PolicySet) -> None:
        """Credential block (P10) should beat analysis strip (P50)."""
        result = loader.evaluate(
            policy_set,
            pii_types=["API_KEY"],
            task_intent="summarize",
        )
        assert result.action == "block"
        assert result.matched_rule.name == "block-credentials"

    def test_disabled_rule_not_matched(self, loader: PolicyLoader, policy_set: PolicySet) -> None:
        result = loader.evaluate(policy_set, pii_types=["PHONE_NUMBER"])
        # Disabled rule should not match
        assert result.matched_rule is None or result.matched_rule.name != "disabled-rule"


class TestPolicyEdgeCases:
    """Edge cases and malformed input handling."""

    def test_empty_rules(self) -> None:
        path = _write_yaml("version: '1.0'\nrules: []")
        loader = PolicyLoader()
        policy_set = loader.load(path)
        assert len(policy_set.rules) == 0

    def test_invalid_action_skipped(self) -> None:
        yaml_content = """
version: "1.0"
rules:
  - name: bad-rule
    action: explode
    match:
      pii_types: [PERSON]
"""
        path = _write_yaml(yaml_content)
        loader = PolicyLoader()
        policy_set = loader.load(path)
        assert len(policy_set.rules) == 0  # Invalid action skipped

    def test_rule_without_match_not_catch_all(self) -> None:
        """A rule with empty match should not be a catch-all."""
        yaml_content = """
version: "1.0"
rules:
  - name: catch-all
    action: block
    match: {}
"""
        path = _write_yaml(yaml_content)
        loader = PolicyLoader()
        policy_set = loader.load(path)
        result = loader.evaluate(policy_set, pii_types=["PERSON"])
        # Empty match has no conditions, so _matches returns False
        assert result.action == "allow"
