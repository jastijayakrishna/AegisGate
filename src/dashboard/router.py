"""
Dashboard API endpoints.

Provides aggregate statistics, health checks, and API key management.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.statistics import get_dashboard_stats
from src.database import get_session
from src.middleware.auth import hash_api_key
from src.models.db_models import ApiKey as APIKey
from src.models.schemas import (
    APIKeyCreate,
    APIKeyCreateResponse,
    APIKeyOut,
    DashboardStats,
    HealthResponse,
)

router = APIRouter(tags=["dashboard"])

_start_time: float | None = None


def set_start_time(t: float) -> None:
    global _start_time
    _start_time = t


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Lightweight health check endpoint."""
    import time
    uptime = time.monotonic() - (_start_time or time.monotonic())
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        database="connected",
        pii_scanner="ready",
        uptime_seconds=round(uptime, 2),
    )


@router.get("/dashboard/stats", response_model=DashboardStats)
async def dashboard_stats(
    session: AsyncSession = Depends(get_session),
) -> DashboardStats:
    """Get aggregate dashboard statistics."""
    stats = await get_dashboard_stats(session)
    return DashboardStats(**stats)


# --- API Key Management ---

@router.post("/api-keys", response_model=APIKeyCreateResponse, status_code=201)
async def create_api_key(
    payload: APIKeyCreate,
    session: AsyncSession = Depends(get_session),
) -> APIKeyCreateResponse:
    """Create a new API key."""
    raw_key = f"ag_live_{secrets.token_urlsafe(32)}"
    key_hash_value = hash_api_key(raw_key)
    key_prefix = raw_key[:8]

    expires_at = None
    if payload.expires_in_days:
        expires_at = datetime.now(UTC) + timedelta(days=payload.expires_in_days)

    db_key = APIKey(
        key_hash=key_hash_value,
        key_prefix=key_prefix,
        name=payload.name,
        scopes=payload.scopes,
        rate_limit_override=payload.rate_limit_override,
        is_active=True,
        expires_at=expires_at,
    )
    session.add(db_key)
    await session.flush()

    return APIKeyCreateResponse(
        key=raw_key,
        details=APIKeyOut(
            id=str(db_key.id),
            key_prefix=key_prefix,
            name=db_key.name,
            scopes=db_key.scopes or [],
            is_active=True,
            created_at=db_key.created_at,
            expires_at=expires_at,
        ),
    )


@router.get("/api-keys", response_model=list[APIKeyOut])
async def list_api_keys(
    session: AsyncSession = Depends(get_session),
) -> list[APIKeyOut]:
    """List all API keys (without exposing the actual key values)."""
    result = await session.execute(
        select(APIKey).order_by(APIKey.created_at.desc())
    )
    keys = result.scalars().all()
    return [
        APIKeyOut(
            id=str(k.id),
            key_prefix=k.key_prefix,
            name=k.name,
            scopes=k.scopes or [],
            is_active=k.is_active,
            created_at=k.created_at,
            expires_at=k.expires_at,
        )
        for k in keys
    ]


@router.delete("/api-keys/{key_id}", status_code=204, response_class=Response)
async def revoke_api_key(
    key_id: str,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Revoke (deactivate) an API key."""
    result = await session.execute(select(APIKey).where(APIKey.id == key_id))
    db_key = result.scalar_one_or_none()
    if db_key is None:
        raise HTTPException(status_code=404, detail="API key not found")
    db_key.is_active = False
    await session.flush()
    return Response(status_code=204)
