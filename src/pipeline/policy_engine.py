"""
Policy engine for AegisGate.

Evaluates governance rules against incoming requests. Rules are loaded from
the database and cached in memory with a configurable TTL.

Supported rule types:
  - pii_block: block requests containing specific PII entity types
  - model_restrict: allowlist/blocklist AI models
  - token_limit: enforce max token limits per request
  - content_filter: block keywords and regex patterns
  - provider_restrict: allowlist/blocklist providers
  - prompt_injection: block/warn on injection attempts
  - data_category_restrict: restrict data categories per provider/model
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db_models import Policy
from src.models.schemas import (
    ClassificationResult,
    InjectionDetectionResult,
    PIIScanResult,
    PolicyEvaluationResult,
    PolicyViolation,
)

logger = logging.getLogger("aegisgate.policy_engine")

_CACHE_TTL_SECONDS = 60.0


class PolicyEngine:
    """
    Rule-based policy enforcement engine.

    Loads policies from the database, caches them in memory,
    and evaluates each request against all active, enabled policies
    ordered by priority (lower number = higher priority).
    """

    def __init__(self) -> None:
        self._policies: list[dict[str, Any]] = []
        self._cache_time: float = 0.0
        self._lock = asyncio.Lock()

    async def load_policies(self, session: AsyncSession) -> None:
        """Load all enabled policies from the database, sorted by priority."""
        async with self._lock:
            result = await session.execute(
                select(Policy)
                .where(Policy.enabled.is_(True))
                .order_by(Policy.priority)
            )
            rows = result.scalars().all()
            self._policies = [
                {
                    "id": str(row.id),
                    "name": row.name,
                    "rule_type": row.rule_type,
                    "rule_config": row.rule_config or {},
                    "action": row.action,
                    "priority": row.priority,
                }
                for row in rows
            ]
            self._cache_time = time.monotonic()
            logger.info("Loaded %d active policies", len(self._policies))

    async def _ensure_loaded(self, session: AsyncSession) -> None:
        """Reload policies if the cache has expired."""
        elapsed = time.monotonic() - self._cache_time
        if not self._policies or elapsed > _CACHE_TTL_SECONDS:
            await self.load_policies(session)

    async def evaluate(
        self,
        session: AsyncSession,
        *,
        provider: str = "",
        model: str = "",
        prompt_text: str = "",
        prompt_token_count: int = 0,
        pii_result: PIIScanResult | None = None,
        classification_result: ClassificationResult | None = None,
        injection_result: InjectionDetectionResult | None = None,
    ) -> PolicyEvaluationResult:
        """
        Evaluate all active policies against the given request context.

        Returns a PolicyEvaluationResult. If any policy's action is "block"
        and the rule matches, the result will have allowed=False.
        """
        await self._ensure_loaded(session)

        violations: list[PolicyViolation] = []
        should_block = False

        for policy in self._policies:
            violation = self._evaluate_single(
                policy,
                provider=provider,
                model=model,
                prompt_text=prompt_text,
                prompt_token_count=prompt_token_count,
                pii_result=pii_result,
                classification_result=classification_result,
                injection_result=injection_result,
            )
            if violation is not None:
                violations.append(violation)
                if violation.action == "block":
                    should_block = True

        action_taken: str | None = None
        if should_block:
            action_taken = "blocked"
        elif violations:
            action_taken = "warned"

        return PolicyEvaluationResult(
            allowed=not should_block,
            violations=violations,
            action_taken=action_taken,
        )

    def _evaluate_single(
        self,
        policy: dict[str, Any],
        *,
        provider: str,
        model: str,
        prompt_text: str,
        prompt_token_count: int,
        pii_result: PIIScanResult | None,
        classification_result: ClassificationResult | None,
        injection_result: InjectionDetectionResult | None,
    ) -> PolicyViolation | None:
        """Evaluate a single policy. Return a violation or None."""
        rule_type = policy["rule_type"]
        config = policy["rule_config"]
        action = policy["action"]

        try:
            if rule_type == "pii_block":
                return self._eval_pii_block(policy, config, action, pii_result)
            elif rule_type == "model_restrict":
                return self._eval_model_restrict(policy, config, action, model)
            elif rule_type == "token_limit":
                return self._eval_token_limit(policy, config, action, prompt_token_count)
            elif rule_type == "content_filter":
                return self._eval_content_filter(policy, config, action, prompt_text)
            elif rule_type == "provider_restrict":
                return self._eval_provider_restrict(policy, config, action, provider)
            elif rule_type == "prompt_injection":
                return self._eval_prompt_injection(policy, config, action, injection_result)
            elif rule_type == "data_category_restrict":
                return self._eval_data_category_restrict(
                    policy, config, action, provider, model, classification_result
                )
            else:
                logger.warning("Unknown policy rule_type: %s", rule_type)
                return None
        except Exception:
            logger.exception("Error evaluating policy '%s'", policy.get("name"))
            return None

    # ------------------------------------------------------------------
    # Rule evaluators
    # ------------------------------------------------------------------

    @staticmethod
    def _eval_pii_block(
        policy: dict[str, Any],
        config: dict[str, Any],
        action: str,
        pii_result: PIIScanResult | None,
    ) -> PolicyViolation | None:
        if pii_result is None or not pii_result.has_pii:
            return None
        blocked_entities: list[str] = config.get("blocked_entities", [])
        if not blocked_entities:
            return None
        found = [e.entity_type for e in pii_result.entities if e.entity_type in blocked_entities]
        if not found:
            return None
        return PolicyViolation(
            policy_id=policy["id"],
            policy_name=policy["name"],
            rule_type="pii_block",
            action=action,
            message=f"Blocked PII entities detected: {', '.join(set(found))}",
        )

    @staticmethod
    def _eval_model_restrict(
        policy: dict[str, Any],
        config: dict[str, Any],
        action: str,
        model: str,
    ) -> PolicyViolation | None:
        if not model:
            return None
        mode = config.get("mode", "allowlist")
        allowed: list[str] = config.get("allowed_models", [])
        blocked: list[str] = config.get("blocked_models", [])
        block_unknown: bool = config.get("block_unknown_models", True)

        if mode == "allowlist":
            if allowed and model not in allowed:
                if block_unknown:
                    return PolicyViolation(
                        policy_id=policy["id"],
                        policy_name=policy["name"],
                        rule_type="model_restrict",
                        action=action,
                        message=f"Model '{model}' is not on the approved list. Approved: {', '.join(allowed)}",
                    )
        elif mode == "blocklist":
            if model in blocked:
                return PolicyViolation(
                    policy_id=policy["id"],
                    policy_name=policy["name"],
                    rule_type="model_restrict",
                    action=action,
                    message=f"Model '{model}' is blocked by policy.",
                )
        return None

    @staticmethod
    def _eval_token_limit(
        policy: dict[str, Any],
        config: dict[str, Any],
        action: str,
        prompt_token_count: int,
    ) -> PolicyViolation | None:
        max_prompt = config.get("max_prompt_tokens", 0)
        if max_prompt and prompt_token_count > max_prompt:
            return PolicyViolation(
                policy_id=policy["id"],
                policy_name=policy["name"],
                rule_type="token_limit",
                action=action,
                message=f"Prompt token count ({prompt_token_count}) exceeds limit ({max_prompt}).",
            )
        return None

    @staticmethod
    def _eval_content_filter(
        policy: dict[str, Any],
        config: dict[str, Any],
        action: str,
        prompt_text: str,
    ) -> PolicyViolation | None:
        if not prompt_text:
            return None
        case_sensitive: bool = config.get("case_sensitive", False)
        search_text = prompt_text if case_sensitive else prompt_text.lower()

        # Keyword check
        keywords: list[str] = config.get("blocked_keywords", [])
        for kw in keywords:
            check_kw = kw if case_sensitive else kw.lower()
            if check_kw in search_text:
                return PolicyViolation(
                    policy_id=policy["id"],
                    policy_name=policy["name"],
                    rule_type="content_filter",
                    action=action,
                    message=f"Content filter triggered: blocked keyword detected.",
                )

        # Regex check
        patterns: list[str] = config.get("blocked_patterns", [])
        flags = 0 if case_sensitive else re.IGNORECASE
        for pat_str in patterns:
            try:
                if re.search(pat_str, prompt_text, flags):
                    return PolicyViolation(
                        policy_id=policy["id"],
                        policy_name=policy["name"],
                        rule_type="content_filter",
                        action=action,
                        message="Content filter triggered: blocked pattern detected.",
                    )
            except re.error:
                logger.warning("Invalid regex in content_filter policy: %s", pat_str)
        return None

    @staticmethod
    def _eval_provider_restrict(
        policy: dict[str, Any],
        config: dict[str, Any],
        action: str,
        provider: str,
    ) -> PolicyViolation | None:
        if not provider:
            return None
        allowed: list[str] = config.get("allowed_providers", [])
        blocked: list[str] = config.get("blocked_providers", [])

        if allowed and provider.lower() not in [p.lower() for p in allowed]:
            return PolicyViolation(
                policy_id=policy["id"],
                policy_name=policy["name"],
                rule_type="provider_restrict",
                action=action,
                message=f"Provider '{provider}' is not allowed. Allowed: {', '.join(allowed)}",
            )
        if blocked and provider.lower() in [p.lower() for p in blocked]:
            return PolicyViolation(
                policy_id=policy["id"],
                policy_name=policy["name"],
                rule_type="provider_restrict",
                action=action,
                message=f"Provider '{provider}' is blocked by policy.",
            )
        return None

    @staticmethod
    def _eval_prompt_injection(
        policy: dict[str, Any],
        config: dict[str, Any],
        action: str,
        injection_result: InjectionDetectionResult | None,
    ) -> PolicyViolation | None:
        if injection_result is None or not injection_result.detected:
            return None
        block_severity: list[str] = config.get("block_severity", ["high"])
        warn_severity: list[str] = config.get("warn_severity", ["medium"])

        severity = injection_result.severity
        if severity in block_severity:
            return PolicyViolation(
                policy_id=policy["id"],
                policy_name=policy["name"],
                rule_type="prompt_injection",
                action="block",
                message=f"Prompt injection detected (severity: {severity}). Request blocked.",
            )
        elif severity in warn_severity:
            return PolicyViolation(
                policy_id=policy["id"],
                policy_name=policy["name"],
                rule_type="prompt_injection",
                action="warn",
                message=f"Prompt injection detected (severity: {severity}). Warning issued.",
            )
        return None

    @staticmethod
    def _eval_data_category_restrict(
        policy: dict[str, Any],
        config: dict[str, Any],
        action: str,
        provider: str,
        model: str,
        classification_result: ClassificationResult | None,
    ) -> PolicyViolation | None:
        if classification_result is None:
            return None
        detected_categories = {c.category for c in classification_result.categories}
        rules: list[dict[str, Any]] = config.get("rules", [])

        for rule in rules:
            category = rule.get("category", "")
            if category not in detected_categories:
                continue

            # Check blocked providers
            blocked_providers: list[str] = rule.get("blocked_providers", [])
            if blocked_providers:
                if "*" in blocked_providers or provider.lower() in [p.lower() for p in blocked_providers]:
                    # Check if there's an allowed override
                    allowed_providers: list[str] = rule.get("allowed_providers", [])
                    if allowed_providers and provider.lower() in [p.lower() for p in allowed_providers]:
                        continue  # Explicitly allowed despite wildcard block
                    message = rule.get("message", f"Data category '{category}' cannot be sent to provider '{provider}'.")
                    return PolicyViolation(
                        policy_id=policy["id"],
                        policy_name=policy["name"],
                        rule_type="data_category_restrict",
                        action=action,
                        message=message,
                    )

            # Check blocked models
            blocked_models: list[str] = rule.get("blocked_models", [])
            if blocked_models and model in blocked_models:
                allowed_models: list[str] = rule.get("allowed_models", [])
                if allowed_models and model in allowed_models:
                    continue
                message = rule.get("message", f"Data category '{category}' cannot be processed by model '{model}'.")
                return PolicyViolation(
                    policy_id=policy["id"],
                    policy_name=policy["name"],
                    rule_type="data_category_restrict",
                    action=action,
                    message=message,
                )

        return None

    @property
    def policy_count(self) -> int:
        """Number of currently cached policies."""
        return len(self._policies)
