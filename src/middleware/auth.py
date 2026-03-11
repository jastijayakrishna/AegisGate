"""
API key authentication middleware.

Validates API keys against hashed values stored in the database.
Supports key-prefix-based lookup for efficient identification.

Uses bcrypt for production-safe password hashing with automatic
fallback to SHA-256 for legacy keys and development convenience.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime

import bcrypt
from fastapi import Depends, HTTPException, Security
from fastapi.security import APIKeyHeader
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.database import get_session
from src.models.db_models import ApiKey as APIKey

logger = logging.getLogger("aegisgate.auth")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_header = APIKeyHeader(name="Authorization", auto_error=False)


def hash_api_key(key: str) -> str:
    """
    Hash an API key using bcrypt for secure storage.
    Returns a bcrypt hash string (60 chars, starts with $2b$).
    """
    return bcrypt.hashpw(key.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")


def _hash_sha256(key: str) -> str:
    """Legacy SHA-256 hash for backward compatibility."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def verify_api_key(raw_key: str, stored_hash: str) -> bool:
    """
    Verify a raw API key against a stored hash.
    Supports both bcrypt ($2b$ prefix) and legacy SHA-256 (64-char hex).
    """
    if stored_hash.startswith("$2b$"):
        try:
            return bcrypt.checkpw(raw_key.encode("utf-8"), stored_hash.encode("utf-8"))
        except Exception:
            return False
    else:
        # SHA-256 fallback for legacy keys
        return _hash_sha256(raw_key) == stored_hash


async def _resolve_key(raw_key: str, session: AsyncSession) -> APIKey | None:
    """Look up an API key by trying bcrypt match on prefix-filtered results."""
    key_prefix = raw_key[:8] if len(raw_key) >= 8 else raw_key

    # First try prefix-based lookup (efficient)
    result = await session.execute(
        select(APIKey).where(
            APIKey.key_prefix == key_prefix,
            APIKey.is_active.is_(True),
        )
    )
    candidates = result.scalars().all()

    # Verify against each candidate
    api_key: APIKey | None = None
    for candidate in candidates:
        if verify_api_key(raw_key, candidate.key_hash):
            api_key = candidate
            break

    # Fallback: try SHA-256 lookup for legacy keys without prefix match
    if api_key is None:
        sha_hash = _hash_sha256(raw_key)
        result = await session.execute(
            select(APIKey).where(
                APIKey.key_hash == sha_hash,
                APIKey.is_active.is_(True),
            )
        )
        api_key = result.scalar_one_or_none()

    if api_key is None:
        return None

    # Check expiration
    if api_key.expires_at is not None and api_key.expires_at < datetime.now(UTC):
        logger.warning("Expired API key used: prefix=%s", api_key.key_prefix)
        return None

    # Update last_used_at (fire-and-forget style, non-blocking)
    await session.execute(
        update(APIKey)
        .where(APIKey.id == api_key.id)
        .values(last_used_at=datetime.now(UTC))
    )

    return api_key


async def get_current_api_key(
    x_api_key: str | None = Security(_api_key_header),
    authorization: str | None = Security(_bearer_header),
    session: AsyncSession = Depends(get_session),
) -> APIKey:
    """
    FastAPI dependency that extracts and validates the API key.

    Supports two header formats:
      - X-API-Key: <key>
      - Authorization: Bearer <key>
    """
    raw_key: str | None = None

    if x_api_key:
        raw_key = x_api_key
    elif authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            raw_key = parts[1]

    if raw_key is None:
        raise HTTPException(status_code=401, detail="Missing API key. Provide X-API-Key header or Authorization: Bearer <key>.")

    api_key = await _resolve_key(raw_key, session)
    if api_key is None:
        raise HTTPException(status_code=401, detail="Invalid or expired API key.")

    return api_key


async def get_optional_api_key(
    x_api_key: str | None = Security(_api_key_header),
    authorization: str | None = Security(_bearer_header),
    session: AsyncSession = Depends(get_session),
) -> APIKey | None:
    """
    Same as get_current_api_key but returns None instead of raising
    when no key is provided (for optional-auth endpoints).
    """
    raw_key: str | None = None
    if x_api_key:
        raw_key = x_api_key
    elif authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            raw_key = parts[1]

    if raw_key is None:
        return None

    return await _resolve_key(raw_key, session)


async def require_admin(api_key: APIKey = Depends(get_current_api_key)) -> APIKey:
    """Dependency that requires the 'admin' scope."""
    scopes = api_key.scopes or []
    if "admin" not in scopes:
        raise HTTPException(status_code=403, detail="Admin scope required for this operation.")
    return api_key
