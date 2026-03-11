"""Tests for the policy simulation API endpoints."""
from __future__ import annotations

import pytest
import pytest_asyncio


@pytest.mark.asyncio
async def test_list_simulations_empty(client):
    """GET /policies/simulations returns empty list when no simulations exist."""
    response = await client.get("/policies/simulations")
    assert response.status_code == 200
    data = response.json()
    assert data["simulations"] == []
    assert data["total"] == 0


@pytest.mark.asyncio
async def test_get_simulation_not_found(client):
    """GET /policies/simulations/{id} returns 404 for nonexistent simulation."""
    response = await client.get("/policies/simulations/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_create_simulation_returns_201(client):
    """POST /policies/simulate with valid body returns 201."""
    payload = {
        "name": "Test simulation",
        "description": "Testing model restrict",
        "proposed_policy": {
            "name": "Block GPT-3.5",
            "rule_type": "model_restrict",
            "rule_config": {"allowed_models": ["gpt-4o"], "mode": "allowlist"},
            "action": "block",
        },
    }
    response = await client.post("/policies/simulate", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["name"] == "Test simulation"
    assert data["status"] == "completed"
    assert data["total_interactions"] >= 0


@pytest.mark.asyncio
async def test_lineage_data_flow_empty(client):
    """GET /lineage/data-flow returns valid structure with empty stages."""
    response = await client.get("/lineage/data-flow?days=7")
    assert response.status_code == 200
    data = response.json()
    assert "stages" in data
    assert "total_interactions" in data
