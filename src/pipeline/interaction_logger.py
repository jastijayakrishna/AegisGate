"""
Structured interaction logger.

Persists every proxied AI request/response to the database as an
Interaction record for audit, compliance, and analytics purposes.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db_models import Interaction
from src.models.schemas import (
    ClassificationResult,
    InjectionDetectionResult,
    PIIScanResult,
    PolicyEvaluationResult,
    ShadowAIDetectionResult,
)

logger = logging.getLogger("aegisgate.interaction_logger")


def _sha256(value: str) -> str:
    """Compute SHA-256 hex digest of a string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _compute_risk_classification(
    pii_result: PIIScanResult | None,
    classification_result: ClassificationResult | None,
    injection_result: InjectionDetectionResult | None,
    policy_result: PolicyEvaluationResult | None,
    is_shadow_ai: bool,
) -> str:
    """Derive an overall risk classification for the interaction."""
    risk = "low"

    # Injection detected → at least high
    if injection_result and injection_result.detected:
        if injection_result.severity == "high":
            return "critical"
        risk = "high"

    # Shadow AI → at least medium
    if is_shadow_ai:
        risk = max(risk, "medium", key=lambda r: ["low", "medium", "high", "critical"].index(r))

    # Policy violations → at least medium
    if policy_result and policy_result.violations:
        has_block = any(v.action == "block" for v in policy_result.violations)
        if has_block:
            risk = max(risk, "high", key=lambda r: ["low", "medium", "high", "critical"].index(r))
        else:
            risk = max(risk, "medium", key=lambda r: ["low", "medium", "high", "critical"].index(r))

    # PII detected → at least medium
    if pii_result and pii_result.has_pii:
        risk = max(risk, "medium", key=lambda r: ["low", "medium", "high", "critical"].index(r))

    # High risk classification from prompt classifier
    if classification_result and classification_result.risk_score >= 0.9:
        risk = max(risk, "high", key=lambda r: ["low", "medium", "high", "critical"].index(r))
    elif classification_result and classification_result.risk_score >= 0.7:
        risk = max(risk, "medium", key=lambda r: ["low", "medium", "high", "critical"].index(r))

    return risk


class InteractionLogger:
    """
    Logs every proxied AI interaction to the database.

    Collects results from all pipeline stages and persists a single
    Interaction record per request.
    """

    async def log(
        self,
        session: AsyncSession,
        *,
        request_id: str,
        user_identity: str = "",
        client_ip: str = "",
        provider: str = "",
        model: str = "",
        endpoint: str = "",
        prompt_text: str = "",
        prompt_token_count: int = 0,
        response_text: str | None = None,
        response_token_count: int | None = None,
        total_tokens: int | None = None,
        latency_ms: int | None = None,
        status_code: int = 200,
        pii_result: PIIScanResult | None = None,
        classification_result: ClassificationResult | None = None,
        injection_result: InjectionDetectionResult | None = None,
        shadow_result: ShadowAIDetectionResult | None = None,
        policy_result: PolicyEvaluationResult | None = None,
        error_message: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Interaction:
        """
        Create and persist an Interaction record.

        All sensitive text fields (prompt, response, user identity, IP)
        are hashed before storage — AegisGate never stores raw content.
        """
        is_shadow = shadow_result.is_shadow_ai if shadow_result else False

        risk_classification = _compute_risk_classification(
            pii_result, classification_result, injection_result, policy_result, is_shadow
        )

        interaction = Interaction(
            request_id=request_id,
            timestamp=datetime.now(UTC),
            user_identity_hash=_sha256(user_identity) if user_identity else _sha256("anonymous"),
            client_ip_hash=_sha256(client_ip) if client_ip else _sha256("unknown"),
            provider=provider,
            model=model,
            endpoint=endpoint,
            prompt_hash=_sha256(prompt_text) if prompt_text else _sha256(""),
            prompt_token_count=prompt_token_count,
            response_hash=_sha256(response_text) if response_text else None,
            response_token_count=response_token_count,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            status_code=status_code,
            # PII
            pii_detected=pii_result.has_pii if pii_result else False,
            pii_types_found=list(pii_result.entity_counts.keys()) if pii_result and pii_result.has_pii else None,
            pii_action_taken=pii_result.action_taken if pii_result and pii_result.has_pii else None,
            # Classification
            prompt_categories=(
                [c.category for c in classification_result.categories]
                if classification_result else None
            ),
            prompt_risk_score=(
                classification_result.risk_score if classification_result else None
            ),
            # Injection
            injection_detected=(
                injection_result.detected if injection_result else False
            ),
            injection_patterns=(
                [
                    {"category": p.category, "pattern": p.pattern, "confidence": p.confidence}
                    for p in injection_result.patterns_matched
                ]
                if injection_result and injection_result.detected else None
            ),
            injection_action_taken=(
                injection_result.recommended_action
                if injection_result and injection_result.detected else None
            ),
            # Shadow AI
            is_shadow_ai=is_shadow,
            # Policy
            policy_violations=(
                [
                    {"policy_id": v.policy_id, "policy_name": v.policy_name, "rule_type": v.rule_type, "message": v.message}
                    for v in policy_result.violations
                ]
                if policy_result and policy_result.violations else None
            ),
            policy_action_taken=policy_result.action_taken if policy_result else None,
            # Risk
            risk_classification=risk_classification,
            # Metadata
            metadata_=metadata,
            error_message=error_message,
        )

        session.add(interaction)
        await session.flush()

        logger.info(
            "Logged interaction id=%s provider=%s model=%s risk=%s",
            interaction.id,
            provider,
            model,
            risk_classification,
        )

        return interaction
