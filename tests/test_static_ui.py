"""
Tests for the static UI dashboard file serving.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import AsyncClient


class TestStaticUI:
    """Verify that the static dashboard assets are served correctly."""

    @pytest.mark.asyncio
    async def test_ui_index_returns_html(self, client: AsyncClient) -> None:
        """GET /ui/index.html should return 200 with HTML content."""
        resp = await client.get("/ui/index.html")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert "AegisGate" in resp.text

    @pytest.mark.asyncio
    async def test_ui_styles_returns_css(self, client: AsyncClient) -> None:
        """GET /ui/styles.css should return 200 with CSS content."""
        resp = await client.get("/ui/styles.css")
        assert resp.status_code == 200
        assert "text/css" in resp.headers.get("content-type", "")
        assert ":root" in resp.text

    @pytest.mark.asyncio
    async def test_ui_app_returns_js(self, client: AsyncClient) -> None:
        """GET /ui/app.js should return 200 with JavaScript content."""
        resp = await client.get("/ui/app.js")
        assert resp.status_code == 200
        content_type = resp.headers.get("content-type", "")
        assert "javascript" in content_type or "text/plain" in content_type
        assert "API" in resp.text

    @pytest.mark.asyncio
    async def test_ui_root_serves_index(self, client: AsyncClient) -> None:
        """GET /ui/ should serve index.html (html=True mode)."""
        resp = await client.get("/ui/")
        assert resp.status_code == 200
        assert "AegisGate" in resp.text

    @pytest.mark.asyncio
    async def test_root_includes_dashboard_link(self, client: AsyncClient) -> None:
        """Root endpoint should include a link to the dashboard."""
        resp = await client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["dashboard"] == "/ui"
