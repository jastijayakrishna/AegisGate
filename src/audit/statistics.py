"""
Usage analytics and statistics queries.

Provides aggregate statistics for the dashboard and audit reporting.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db_models import AiInventory, Interaction, ShadowAiEvent


async def get_dashboard_stats(session: AsyncSession) -> dict[str, Any]:
    """Compute aggregate statistics for the dashboard."""
    now = datetime.now(UTC)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    # Total interactions
    total_q = await session.execute(select(func.count(Interaction.id)))
    total_interactions = total_q.scalar() or 0

    # Interactions today
    today_q = await session.execute(
        select(func.count(Interaction.id)).where(Interaction.timestamp >= today_start)
    )
    interactions_today = today_q.scalar() or 0

    # Total tokens
    tokens_q = await session.execute(
        select(func.coalesce(func.sum(Interaction.total_tokens), 0))
    )
    total_tokens = tokens_q.scalar() or 0

    # Unique users
    users_q = await session.execute(
        select(func.count(distinct(Interaction.user_identity_hash)))
    )
    unique_users = users_q.scalar() or 0

    # PII detections
    pii_q = await session.execute(
        select(func.count(Interaction.id)).where(Interaction.pii_detected.is_(True))
    )
    pii_detections = pii_q.scalar() or 0

    # Injection attempts
    injection_q = await session.execute(
        select(func.count(Interaction.id)).where(Interaction.injection_detected.is_(True))
    )
    injection_attempts = injection_q.scalar() or 0

    # Shadow AI events
    shadow_q = await session.execute(select(func.count(ShadowAiEvent.id)))
    shadow_ai_events = shadow_q.scalar() or 0

    # Policy violations
    violations_q = await session.execute(
        select(func.count(Interaction.id)).where(Interaction.policy_action_taken.isnot(None))
    )
    policy_violations_count = violations_q.scalar() or 0

    # Active models
    models_q = await session.execute(
        select(func.count(AiInventory.id)).where(AiInventory.deployment_status == "active")
    )
    active_models = models_q.scalar() or 0

    # Risk breakdown
    risk_q = await session.execute(
        select(Interaction.risk_classification, func.count(Interaction.id))
        .group_by(Interaction.risk_classification)
    )
    risk_breakdown = {row[0]: row[1] for row in risk_q.all()}

    # Top models (top 10)
    top_models_q = await session.execute(
        select(Interaction.model, func.count(Interaction.id).label("count"))
        .group_by(Interaction.model)
        .order_by(func.count(Interaction.id).desc())
        .limit(10)
    )
    top_models = [{"model": row[0], "count": row[1]} for row in top_models_q.all()]

    # Top categories
    # Since prompt_categories is JSON, we do a basic query and aggregate in Python
    cats_q = await session.execute(
        select(Interaction.prompt_categories).where(Interaction.prompt_categories.isnot(None))
    )
    category_counts: dict[str, int] = {}
    for row in cats_q.all():
        cats = row[0] if row[0] else []
        if isinstance(cats, list):
            for cat in cats:
                if cat != "general":
                    category_counts[cat] = category_counts.get(cat, 0) + 1
    top_categories = sorted(
        [{"category": k, "count": v} for k, v in category_counts.items()],
        key=lambda x: x["count"],
        reverse=True,
    )[:10]

    return {
        "total_interactions": total_interactions,
        "interactions_today": interactions_today,
        "total_tokens": total_tokens,
        "unique_users": unique_users,
        "pii_detections": pii_detections,
        "injection_attempts": injection_attempts,
        "shadow_ai_events": shadow_ai_events,
        "policy_violations_count": policy_violations_count,
        "active_models": active_models,
        "risk_breakdown": risk_breakdown,
        "top_models": top_models,
        "top_categories": top_categories,
    }
