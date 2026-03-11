"""
YAML Policy-as-Code Loader.

Loads privacy and security policies from YAML files, enabling
version-controlled, git-reviewable policy definitions.

Supports:
- PII action rules (strip/mask/block by entity type, task intent, domain)
- Model restrictions (allow/block specific models)
- Rate limiting overrides per policy
- Cascading rules with priority ordering

Example aegis-policy.yaml:
    rules:
      - name: block-credentials
        match: { pii_types: [API_KEY, DATABASE_CONNECTION] }
        action: block
      - name: strip-for-analysis
        match: { task_intent: [summarize, analyze] }
        action: strip
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("aegisgate.policy_loader")

# Use pyyaml if available, otherwise fall back to a minimal parser
try:
    import yaml

    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False


# ---------------------------------------------------------------------------
# Policy rule dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PolicyMatch:
    """Conditions under which a policy rule applies."""

    pii_types: frozenset[str] = frozenset()
    task_intents: frozenset[str] = frozenset()
    domains: frozenset[str] = frozenset()
    models: frozenset[str] = frozenset()
    providers: frozenset[str] = frozenset()
    min_entity_count: int = 0


@dataclass(frozen=True, slots=True)
class PolicyRule:
    """A single policy rule loaded from YAML."""

    name: str
    match: PolicyMatch
    action: str  # "strip", "mask", "block", "allow", "deny"
    priority: int = 100  # lower = higher priority
    reason: str = ""
    enabled: bool = True


@dataclass
class PolicySet:
    """A complete set of loaded policy rules."""

    rules: list[PolicyRule] = field(default_factory=list)
    source_file: str = ""
    version: str = ""

    @property
    def active_rules(self) -> list[PolicyRule]:
        """Return enabled rules sorted by priority (lower first)."""
        return sorted(
            [r for r in self.rules if r.enabled],
            key=lambda r: r.priority,
        )


@dataclass(slots=True)
class PolicyEvaluation:
    """Result of evaluating policies against a request."""

    matched_rule: PolicyRule | None = None
    action: str = "allow"
    reason: str = ""

    @property
    def blocked(self) -> bool:
        return self.action == "block"


# ---------------------------------------------------------------------------
# Policy loader
# ---------------------------------------------------------------------------


class PolicyLoader:
    """
    Loads and evaluates YAML policy files.

    Usage:
        loader = PolicyLoader()
        policy_set = loader.load("aegis-policy.yaml")
        result = loader.evaluate(
            policy_set,
            pii_types=["PERSON", "US_SSN"],
            task_intent="summarize",
            domain="medical",
        )
    """

    def load(self, path: str | Path) -> PolicySet:
        """
        Load policy rules from a YAML file.

        Parameters
        ----------
        path : str or Path
            Path to the YAML policy file.

        Returns
        -------
        PolicySet with all parsed rules.

        Raises
        ------
        FileNotFoundError if file doesn't exist.
        ValueError if YAML is malformed.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Policy file not found: {path}")

        if not YAML_AVAILABLE:
            raise ImportError(
                "PyYAML is required for YAML policy files. "
                "Install with: pip install pyyaml"
            )

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Policy file must be a YAML mapping, got {type(data).__name__}")

        rules = []
        for i, rule_data in enumerate(data.get("rules", [])):
            try:
                rule = self._parse_rule(rule_data, index=i)
                rules.append(rule)
            except Exception as exc:
                logger.warning("Skipping invalid rule #%d: %s", i, exc)

        policy_set = PolicySet(
            rules=rules,
            source_file=str(path),
            version=str(data.get("version", "1.0")),
        )
        logger.info(
            "Loaded %d policy rules from %s (version %s)",
            len(rules), path.name, policy_set.version,
        )
        return policy_set

    def _parse_rule(self, data: dict[str, Any], index: int) -> PolicyRule:
        """Parse a single rule from YAML dict."""
        name = data.get("name", f"rule_{index}")
        action = data.get("action", "allow")
        if action not in ("strip", "mask", "block", "allow", "deny"):
            raise ValueError(f"Invalid action '{action}' in rule '{name}'")

        match_data = data.get("match", {})
        match = PolicyMatch(
            pii_types=frozenset(match_data.get("pii_types", [])),
            task_intents=frozenset(match_data.get("task_intent", [])),
            domains=frozenset(match_data.get("domain", [])),
            models=frozenset(match_data.get("models", [])),
            providers=frozenset(match_data.get("providers", [])),
            min_entity_count=match_data.get("min_entity_count", 0),
        )

        return PolicyRule(
            name=name,
            match=match,
            action=action,
            priority=data.get("priority", 100),
            reason=data.get("reason", ""),
            enabled=data.get("enabled", True),
        )

    def evaluate(
        self,
        policy_set: PolicySet,
        *,
        pii_types: list[str] | None = None,
        task_intent: str = "",
        domain: str = "",
        model: str = "",
        provider: str = "",
        entity_count: int = 0,
    ) -> PolicyEvaluation:
        """
        Evaluate all active rules against a request context.

        Returns the first matching rule (by priority).
        """
        pii_set = set(pii_types or [])

        for rule in policy_set.active_rules:
            if self._matches(rule.match, pii_set, task_intent, domain, model, provider, entity_count):
                return PolicyEvaluation(
                    matched_rule=rule,
                    action=rule.action,
                    reason=rule.reason or f"Matched policy rule: {rule.name}",
                )

        return PolicyEvaluation(action="allow", reason="No policy rules matched.")

    @staticmethod
    def _matches(
        match: PolicyMatch,
        pii_types: set[str],
        task_intent: str,
        domain: str,
        model: str,
        provider: str,
        entity_count: int,
    ) -> bool:
        """Check if a rule's match conditions are satisfied."""
        # All non-empty conditions must match (AND logic)
        if match.pii_types and not match.pii_types.intersection(pii_types):
            return False
        if match.task_intents and task_intent not in match.task_intents:
            return False
        if match.domains and domain not in match.domains:
            return False
        if match.models and model not in match.models:
            return False
        if match.providers and provider not in match.providers:
            return False
        if match.min_entity_count > 0 and entity_count < match.min_entity_count:
            return False

        # At least one condition must be specified (avoid catch-all matches)
        has_any_condition = (
            match.pii_types
            or match.task_intents
            or match.domains
            or match.models
            or match.providers
            or match.min_entity_count > 0
        )
        return has_any_condition
