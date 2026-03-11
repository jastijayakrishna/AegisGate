"""
Inventory API endpoints.

Provides CRUD access to the auto-generated AI system inventory,
data-flow mapping, and regulatory export endpoints.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from src.database import get_session
from src.inventory.registry import InventoryRegistry
from src.models.schemas import (
    AISystemOut,
    AISystemUpdate,
    DataFlowCategory,
    DataFlowEntry,
    DataFlowResponse,
    InventoryListResponse,
)

router = APIRouter(prefix="/inventory", tags=["inventory"])

_registry = InventoryRegistry()


def _system_to_out(entry: Any) -> AISystemOut:
    return AISystemOut(
        id=str(entry.id),
        provider=entry.provider,
        model=entry.model,
        model_family=entry.model_family,
        first_seen=entry.first_seen,
        last_seen=entry.last_seen,
        total_requests=entry.total_requests or 0,
        total_tokens=entry.total_tokens or 0,
        unique_users=entry.unique_users or 0,
        risk_tier=entry.risk_tier or "unassessed",
        data_categories_seen=entry.data_categories_seen,
        deployment_status=entry.deployment_status or "active",
        owner=entry.owner,
        purpose=entry.purpose,
        review_date=entry.review_date,
        regulatory_flags=entry.regulatory_flags,
    )


@router.get("/systems", response_model=InventoryListResponse)
async def list_systems(
    session: AsyncSession = Depends(get_session),
) -> InventoryListResponse:
    """List all discovered AI systems."""
    entries = await _registry.get_all(session)
    systems = [_system_to_out(e) for e in entries]
    unreviewed = sum(1 for s in systems if s.owner is None)
    high_risk = sum(1 for s in systems if s.risk_tier == "high")
    return InventoryListResponse(
        systems=systems,
        total_systems=len(systems),
        unreviewed_count=unreviewed,
        high_risk_count=high_risk,
    )


@router.get("/systems/export")
async def export_systems(
    format: str = Query("csv", description="Export format: csv, eu_ai_act, iso_42001, nist_ai_rmf"),
    session: AsyncSession = Depends(get_session),
) -> Any:
    """Export inventory in regulatory or generic formats."""
    entries = await _registry.get_all(session)
    systems = [_system_to_out(e) for e in entries]

    if format == "csv":
        return _export_csv(systems)
    elif format == "eu_ai_act":
        return _export_eu_ai_act(systems)
    elif format == "iso_42001":
        return _export_iso_42001(systems)
    elif format == "nist_ai_rmf":
        return _export_nist_ai_rmf(systems)
    else:
        return _export_csv(systems)


@router.get("/systems/{system_id}", response_model=AISystemOut)
async def get_system(
    system_id: str,
    session: AsyncSession = Depends(get_session),
) -> AISystemOut:
    """Get detailed view of a single AI system."""
    entry = await _registry.get_by_id(session, system_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="AI system not found")
    return _system_to_out(entry)


@router.put("/systems/{system_id}", response_model=AISystemOut)
async def update_system(
    system_id: str,
    update: AISystemUpdate,
    session: AsyncSession = Depends(get_session),
) -> AISystemOut:
    """Update metadata on an existing AI system (owner, purpose, etc.)."""
    entry = await _registry.update_metadata(
        session,
        system_id,
        owner=update.owner,
        purpose=update.purpose,
        review_date=update.review_date,
        deployment_status=update.deployment_status,
        regulatory_flags=update.regulatory_flags,
    )
    if entry is None:
        raise HTTPException(status_code=404, detail="AI system not found")
    return _system_to_out(entry)


@router.get("/data-flow", response_model=DataFlowResponse)
async def get_data_flow(
    session: AsyncSession = Depends(get_session),
) -> DataFlowResponse:
    """Show which data categories flow to which AI providers."""
    flows = await _registry.get_data_flows(session)
    data_flow_cats = [
        DataFlowCategory(
            category=f["category"],
            providers=[
                DataFlowEntry(
                    provider=p["provider"],
                    model=p["model"],
                    request_count=p["request_count"],
                    percentage=p["percentage"],
                )
                for p in f["providers"]
            ],
        )
        for f in flows
    ]
    return DataFlowResponse(data_flows=data_flow_cats)


# --- Export helpers ---

def _export_csv(systems: list[AISystemOut]) -> StreamingResponse:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Provider", "Model", "Model Family", "First Seen", "Last Seen",
        "Total Requests", "Total Tokens", "Unique Users", "Risk Tier",
        "Data Categories", "Status", "Owner", "Purpose",
    ])
    for s in systems:
        writer.writerow([
            s.provider, s.model, s.model_family or "",
            s.first_seen.isoformat(), s.last_seen.isoformat(),
            s.total_requests, s.total_tokens, s.unique_users,
            s.risk_tier, ", ".join(s.data_categories_seen or []),
            s.deployment_status, s.owner or "", s.purpose or "",
        ])
    output.seek(0)
    return StreamingResponse(
        content=iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ai_inventory.csv"},
    )


def _export_eu_ai_act(systems: list[AISystemOut]) -> dict[str, Any]:
    """EU AI Act Article 6 registration format."""
    return {
        "format": "eu_ai_act",
        "generated_at": datetime.now(UTC).isoformat(),
        "organization": "Organization Name",
        "ai_systems": [
            {
                "system_name": f"{s.provider} - {s.model}",
                "provider": s.provider,
                "model": s.model,
                "risk_category": _eu_risk_category(s.risk_tier),
                "purpose": s.purpose or "Not documented",
                "deployment_status": s.deployment_status,
                "first_deployed": s.first_seen.isoformat(),
                "responsible_person": s.owner or "Unassigned",
                "data_categories_processed": s.data_categories_seen or [],
                "review_date": s.review_date.isoformat() if s.review_date else None,
            }
            for s in systems
        ],
    }


def _export_iso_42001(systems: list[AISystemOut]) -> dict[str, Any]:
    """ISO 42001 AI management system inventory."""
    return {
        "format": "iso_42001",
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": "AI Management System Inventory",
        "systems": [
            {
                "identifier": str(s.id),
                "name": f"{s.provider}/{s.model}",
                "classification": s.risk_tier,
                "lifecycle_stage": s.deployment_status,
                "owner": s.owner or "Unassigned",
                "purpose": s.purpose or "Not documented",
                "data_handled": s.data_categories_seen or [],
                "usage_metrics": {
                    "total_requests": s.total_requests,
                    "total_tokens": s.total_tokens,
                    "unique_users": s.unique_users,
                },
                "last_review": s.review_date.isoformat() if s.review_date else None,
            }
            for s in systems
        ],
    }


def _export_nist_ai_rmf(systems: list[AISystemOut]) -> dict[str, Any]:
    """NIST AI RMF MAP function inventory."""
    return {
        "format": "nist_ai_rmf",
        "generated_at": datetime.now(UTC).isoformat(),
        "function": "MAP",
        "task": "MAP 1.1 - AI System Cataloging",
        "catalog": [
            {
                "system_id": str(s.id),
                "provider": s.provider,
                "model": s.model,
                "model_family": s.model_family,
                "risk_level": s.risk_tier,
                "intended_use": s.purpose or "Not documented",
                "deployment_context": s.deployment_status,
                "data_types": s.data_categories_seen or [],
                "stakeholders": {"owner": s.owner or "Unassigned"},
                "metrics": {
                    "total_interactions": s.total_requests,
                    "total_tokens": s.total_tokens,
                    "unique_users": s.unique_users,
                    "active_since": s.first_seen.isoformat(),
                    "last_active": s.last_seen.isoformat(),
                },
            }
            for s in systems
        ],
    }


def _eu_risk_category(risk_tier: str) -> str:
    mapping = {
        "high": "High Risk",
        "medium": "Limited Risk",
        "low": "Minimal Risk",
        "unassessed": "Unclassified",
    }
    return mapping.get(risk_tier, "Unclassified")
