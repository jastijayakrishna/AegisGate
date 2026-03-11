"""
Compliance evidence export generator.

Produces audit-ready evidence packages for regulatory compliance
(EU AI Act, ISO 42001, NIST AI RMF, SOC 2, etc.).
"""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db_models import AuditEvent, Interaction
from src.models.schemas import ComplianceEvidenceExport


async def generate_evidence(
    session: AsyncSession,
    *,
    period_start: datetime,
    period_end: datetime,
    export_format: str = "json",
) -> ComplianceEvidenceExport:
    """
    Generate a compliance evidence bundle for the given time period.

    Includes summary statistics and detailed interaction records
    suitable for auditors.
    """
    # Query interactions in the period
    interactions_q = await session.execute(
        select(Interaction)
        .where(
            Interaction.timestamp >= period_start,
            Interaction.timestamp <= period_end,
        )
        .order_by(Interaction.timestamp)
    )
    interactions = interactions_q.scalars().all()

    # Compute summary
    total = len(interactions)
    pii_count = sum(1 for i in interactions if i.pii_detected)
    injection_count = sum(1 for i in interactions if i.injection_detected)
    shadow_count = sum(1 for i in interactions if i.is_shadow_ai)
    blocked_count = sum(1 for i in interactions if i.policy_action_taken == "blocked")

    risk_breakdown: dict[str, int] = {}
    provider_breakdown: dict[str, int] = {}
    model_breakdown: dict[str, int] = {}

    for interaction in interactions:
        risk = interaction.risk_classification or "low"
        risk_breakdown[risk] = risk_breakdown.get(risk, 0) + 1
        provider_breakdown[interaction.provider] = provider_breakdown.get(interaction.provider, 0) + 1
        model_breakdown[interaction.model] = model_breakdown.get(interaction.model, 0) + 1

    summary: dict[str, Any] = {
        "total_interactions": total,
        "pii_detections": pii_count,
        "injection_attempts": injection_count,
        "shadow_ai_detections": shadow_count,
        "policy_blocks": blocked_count,
        "risk_breakdown": risk_breakdown,
        "provider_breakdown": provider_breakdown,
        "model_breakdown": model_breakdown,
        "compliance_score": _compute_compliance_score(
            total, pii_count, injection_count, shadow_count, blocked_count
        ),
    }

    # Serialize interaction records (without raw content for privacy)
    data: list[dict[str, Any]] = []
    for interaction in interactions:
        data.append({
            "id": str(interaction.id),
            "timestamp": interaction.timestamp.isoformat() if interaction.timestamp else "",
            "provider": interaction.provider,
            "model": interaction.model,
            "endpoint": interaction.endpoint,
            "prompt_token_count": interaction.prompt_token_count,
            "response_token_count": interaction.response_token_count,
            "total_tokens": interaction.total_tokens,
            "latency_ms": interaction.latency_ms,
            "status_code": interaction.status_code,
            "pii_detected": interaction.pii_detected,
            "pii_types_found": interaction.pii_types_found,
            "pii_action_taken": interaction.pii_action_taken,
            "prompt_categories": interaction.prompt_categories,
            "prompt_risk_score": interaction.prompt_risk_score,
            "injection_detected": interaction.injection_detected,
            "injection_action_taken": interaction.injection_action_taken,
            "is_shadow_ai": interaction.is_shadow_ai,
            "policy_violations": interaction.policy_violations,
            "policy_action_taken": interaction.policy_action_taken,
            "risk_classification": interaction.risk_classification,
        })

    return ComplianceEvidenceExport(
        export_format=export_format,
        generated_at=datetime.now(UTC),
        period_start=period_start,
        period_end=period_end,
        total_interactions=total,
        summary=summary,
        data=data,
    )


def _compute_compliance_score(
    total: int,
    pii_count: int,
    injection_count: int,
    shadow_count: int,
    blocked_count: int,
) -> float:
    """
    Compute a simple compliance score (0-100).

    Factors:
      - PII detection rate (are we catching PII?)
      - Injection detection rate
      - Shadow AI detection rate
      - Policy enforcement rate

    Higher score = better governance posture.
    """
    if total == 0:
        return 100.0

    # Start at 100, deduct for issues
    score = 100.0

    # PII leakage penalty (PII found but not blocked/redacted)
    if pii_count > 0:
        pii_rate = pii_count / total
        score -= min(20, pii_rate * 100)

    # Injection attempts penalty
    if injection_count > 0:
        injection_rate = injection_count / total
        score -= min(15, injection_rate * 100)

    # Shadow AI penalty
    if shadow_count > 0:
        shadow_rate = shadow_count / total
        score -= min(15, shadow_rate * 100)

    # Bonus for active enforcement
    if blocked_count > 0:
        enforcement_rate = blocked_count / max(pii_count + injection_count, 1)
        score += min(10, enforcement_rate * 10)

    return max(0.0, min(100.0, round(score, 1)))


def export_to_csv(evidence: ComplianceEvidenceExport) -> str:
    """Convert evidence data to CSV string."""
    output = io.StringIO()
    if not evidence.data:
        return ""
    writer = csv.DictWriter(output, fieldnames=evidence.data[0].keys())
    writer.writeheader()
    for row in evidence.data:
        writer.writerow({
            k: json.dumps(v) if isinstance(v, (list, dict)) else v
            for k, v in row.items()
        })
    return output.getvalue()
