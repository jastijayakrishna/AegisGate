"""
Audit API endpoints.

Provides access to interaction logs, audit events, and compliance
evidence export functionality.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.evidence_generator import export_to_csv, generate_evidence
from src.database import get_session
from src.models.db_models import AuditEvent, Interaction, Policy
from src.models.schemas import (
    AuditEventOut,
    ComplianceEvidenceExport,
    InteractionListResponse,
    InteractionOut,
    PolicyCreate,
    PolicyOut,
    PolicyUpdate,
)

router = APIRouter(prefix="/audit", tags=["audit"])


# --- Interactions ---

@router.get("/interactions", response_model=InteractionListResponse)
async def list_interactions(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    provider: str | None = None,
    model: str | None = None,
    risk: str | None = None,
    pii_only: bool = False,
    injection_only: bool = False,
    shadow_only: bool = False,
    session: AsyncSession = Depends(get_session),
) -> InteractionListResponse:
    """List interactions with filtering and pagination."""
    query = select(Interaction).order_by(Interaction.timestamp.desc())

    if provider:
        query = query.where(Interaction.provider == provider)
    if model:
        query = query.where(Interaction.model == model)
    if risk:
        query = query.where(Interaction.risk_classification == risk)
    if pii_only:
        query = query.where(Interaction.pii_detected.is_(True))
    if injection_only:
        query = query.where(Interaction.injection_detected.is_(True))
    if shadow_only:
        query = query.where(Interaction.is_shadow_ai.is_(True))

    # Count total
    count_query = select(func.count()).select_from(query.subquery())
    total_result = await session.execute(count_query)
    total = total_result.scalar() or 0

    # Paginate
    offset = (page - 1) * page_size
    query = query.offset(offset).limit(page_size)
    result = await session.execute(query)
    rows = result.scalars().all()

    interactions = [
        InteractionOut(
            id=str(r.id),
            request_id=r.request_id,
            timestamp=r.timestamp,
            provider=r.provider,
            model=r.model,
            endpoint=r.endpoint,
            prompt_token_count=r.prompt_token_count,
            response_token_count=r.response_token_count,
            total_tokens=r.total_tokens,
            latency_ms=r.latency_ms,
            status_code=r.status_code,
            pii_detected=r.pii_detected,
            pii_types_found=r.pii_types_found,
            pii_action_taken=r.pii_action_taken,
            prompt_categories=r.prompt_categories,
            prompt_risk_score=r.prompt_risk_score,
            injection_detected=r.injection_detected,
            injection_action_taken=r.injection_action_taken,
            is_shadow_ai=r.is_shadow_ai,
            policy_violations=r.policy_violations,
            policy_action_taken=r.policy_action_taken,
            risk_classification=r.risk_classification,
        )
        for r in rows
    ]

    return InteractionListResponse(
        interactions=interactions,
        total=total,
        page=page,
        page_size=page_size,
    )


# --- Audit Events ---

@router.get("/events", response_model=list[AuditEventOut])
async def list_audit_events(
    limit: int = Query(100, ge=1, le=1000),
    event_type: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> list[AuditEventOut]:
    """List system audit events."""
    query = select(AuditEvent).order_by(AuditEvent.timestamp.desc()).limit(limit)
    if event_type:
        query = query.where(AuditEvent.event_type == event_type)
    result = await session.execute(query)
    rows = result.scalars().all()
    return [
        AuditEventOut(
            id=str(r.id),
            timestamp=r.timestamp,
            event_type=r.event_type,
            actor=r.actor,
            details=r.details or {},
        )
        for r in rows
    ]


# --- Evidence Export ---

@router.get("/evidence/export")
async def export_evidence(
    days: int = Query(30, ge=1, le=365),
    format: str = Query("json", description="json or csv"),
    session: AsyncSession = Depends(get_session),
) -> Any:
    """Export compliance evidence for the specified period."""
    period_end = datetime.now(UTC)
    period_start = period_end - timedelta(days=days)

    evidence = await generate_evidence(
        session,
        period_start=period_start,
        period_end=period_end,
        export_format=format,
    )

    if format == "csv":
        csv_content = export_to_csv(evidence)
        return StreamingResponse(
            content=iter([csv_content]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=aegisgate_evidence_{days}d.csv"},
        )

    return evidence.model_dump()


# --- Policy CRUD ---

@router.get("/policies", response_model=list[PolicyOut])
async def list_policies(
    session: AsyncSession = Depends(get_session),
) -> list[PolicyOut]:
    """List all governance policies."""
    result = await session.execute(select(Policy).order_by(Policy.priority))
    rows = result.scalars().all()
    return [
        PolicyOut(
            id=str(r.id),
            name=r.name,
            description=r.description,
            rule_type=r.rule_type,
            rule_config=r.rule_config or {},
            action=r.action,
            enabled=r.enabled,
            priority=r.priority,
            created_at=r.created_at,
            updated_at=r.updated_at,
        )
        for r in rows
    ]


@router.post("/policies", response_model=PolicyOut, status_code=201)
async def create_policy(
    policy: PolicyCreate,
    session: AsyncSession = Depends(get_session),
) -> PolicyOut:
    """Create a new governance policy."""
    db_policy = Policy(
        name=policy.name,
        description=policy.description,
        rule_type=policy.rule_type,
        rule_config=policy.rule_config,
        action=policy.action,
        enabled=policy.enabled,
        priority=policy.priority,
    )
    session.add(db_policy)
    await session.flush()
    return PolicyOut(
        id=str(db_policy.id),
        name=db_policy.name,
        description=db_policy.description,
        rule_type=db_policy.rule_type,
        rule_config=db_policy.rule_config or {},
        action=db_policy.action,
        enabled=db_policy.enabled,
        priority=db_policy.priority,
        created_at=db_policy.created_at,
        updated_at=db_policy.updated_at,
    )


@router.put("/policies/{policy_id}", response_model=PolicyOut)
async def update_policy(
    policy_id: str,
    update: PolicyUpdate,
    session: AsyncSession = Depends(get_session),
) -> PolicyOut:
    """Update an existing governance policy."""
    result = await session.execute(select(Policy).where(Policy.id == policy_id))
    db_policy = result.scalar_one_or_none()
    if db_policy is None:
        raise HTTPException(status_code=404, detail="Policy not found")

    if update.name is not None:
        db_policy.name = update.name
    if update.description is not None:
        db_policy.description = update.description
    if update.rule_config is not None:
        db_policy.rule_config = update.rule_config
    if update.action is not None:
        db_policy.action = update.action
    if update.enabled is not None:
        db_policy.enabled = update.enabled
    if update.priority is not None:
        db_policy.priority = update.priority

    db_policy.updated_at = datetime.now(UTC)
    await session.flush()

    return PolicyOut(
        id=str(db_policy.id),
        name=db_policy.name,
        description=db_policy.description,
        rule_type=db_policy.rule_type,
        rule_config=db_policy.rule_config or {},
        action=db_policy.action,
        enabled=db_policy.enabled,
        priority=db_policy.priority,
        created_at=db_policy.created_at,
        updated_at=db_policy.updated_at,
    )


@router.delete("/policies/{policy_id}", status_code=204, response_class=Response)
async def delete_policy(
    policy_id: str,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Delete a governance policy."""
    result = await session.execute(select(Policy).where(Policy.id == policy_id))
    db_policy = result.scalar_one_or_none()
    if db_policy is None:
        raise HTTPException(status_code=404, detail="Policy not found")
    await session.delete(db_policy)
    return Response(status_code=204)
