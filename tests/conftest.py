"""
Shared test fixtures for AegisGate test suite.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force test database
os.environ["AEGISGATE_DATABASE_URL"] = "sqlite+aiosqlite:///./test_aegisgate.db"
os.environ["AEGISGATE_REQUIRE_AUTH"] = "false"
os.environ["AEGISGATE_PII_ENABLED"] = "false"  # Skip PII in most tests (slow init)
os.environ["AEGISGATE_ADMIN_API_KEY"] = "ag_test_admin_key_for_testing"


@pytest.fixture(scope="session")
def event_loop():
    """Create a session-scoped event loop."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def app():
    """Create the FastAPI app with test database."""
    from src.main import app as fastapi_app
    from src.database import init_db, close_db

    await init_db(os.environ["AEGISGATE_DATABASE_URL"])
    yield fastapi_app
    await close_db()

    # Clean up test database
    db_path = Path("./test_aegisgate.db")
    if db_path.exists():
        db_path.unlink(missing_ok=True)


@pytest_asyncio.fixture
async def client(app) -> AsyncGenerator[AsyncClient, None]:
    """Async HTTP client for testing endpoints."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Direct database session for test assertions."""
    from src.database import get_session

    async for session in get_session():
        yield session
        break
