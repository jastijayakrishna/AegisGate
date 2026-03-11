"""
Policy simulation API endpoints.

Allows users to evaluate hypothetical policies against historical
interaction data and see projected impact before enabling them.
"""

from __future__ import annotations

import uuid as uuid_mod

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import Settings
from src.database import get_session
from src.dependencies import get_cached_settings
from src.models.db_models import PolicySimulation, SimulationResult
from src.models.schemas import (
    SimulationDetailResponse,
    SimulationListResponse,
    SimulationOut,
    SimulationRequest,
    SimulationResultOut,
)
from src.simulation.engine import PolicySimulationEngine

router = APIRouter(prefix="/policies", tags=["policies"])


def _simulation_to_out(sim: PolicySimulation) -> SimulationOut:
    """Convert a PolicySimulation ORM instance to the output schema."""
    return SimulationOut(
        id=str(sim.id),
        name=sim.name,
        description=sim.description,
        status=sim.status,
        proposed_policy=sim.proposed_policy,
        filter_criteria=sim.filter_criteria,
        total_interactions=sim.total_interactions,
        would_block=sim.would_block,
        would_warn=sim.would_warn,
        would_allow=sim.would_allow,
        impact_percentage=sim.impact_percentage,
        error_message=sim.error_message,
        created_at=sim.created_at,
        completed_at=sim.completed_at,
    )


@router.post(
    "/simulate",
    response_model=SimulationOut,
    status_code=201,
)
async def create_simulation(
    payload: SimulationRequest,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_cached_settings),
) -> SimulationOut:
    """Create and run a policy simulation."""
    simulation = PolicySimulation(
        name=payload.name,
        description=payload.description,
        proposed_policy=payload.proposed_policy.model_dump(),
        filter_criteria=payload.filter_criteria,
        status="pending",
    )
    session.add(simulation)
    await session.flush()

    engine = PolicySimulationEngine(batch_size=settings.simulation_batch_size)
    simulation = await engine.run_simulation(session, str(simulation.id))

    return _simulation_to_out(simulation)


@router.get(
    "/simulations",
    response_model=SimulationListResponse,
)
async def list_simulations(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> SimulationListResponse:
    """List all policy simulations with optional status filter."""
    query = select(PolicySimulation).order_by(PolicySimulation.created_at.desc())
    count_query = select(func.count(PolicySimulation.id))

    if status:
        query = query.where(PolicySimulation.status == status)
        count_query = count_query.where(PolicySimulation.status == status)

    total_result = await session.execute(count_query)
    total = total_result.scalar() or 0

    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await session.execute(query)
    simulations = result.scalars().all()

    return SimulationListResponse(
        simulations=[_simulation_to_out(s) for s in simulations],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/simulations/{simulation_id}",
    response_model=SimulationDetailResponse,
)
async def get_simulation(
    simulation_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
) -> SimulationDetailResponse:
    """Get simulation details with paginated per-interaction results."""
    try:
        sim_uuid = uuid_mod.UUID(simulation_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Simulation not found")
    sim_q = await session.execute(
        select(PolicySimulation)
        .where(PolicySimulation.id == sim_uuid)
    )
    simulation = sim_q.scalar_one_or_none()
    if simulation is None:
        raise HTTPException(status_code=404, detail="Simulation not found")

    # Count total results
    count_q = await session.execute(
        select(func.count(SimulationResult.id))
        .where(SimulationResult.simulation_id == simulation_id)
    )
    total_results = count_q.scalar() or 0

    # Paginated results
    results_q = await session.execute(
        select(SimulationResult)
        .where(SimulationResult.simulation_id == simulation_id)
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    results = results_q.scalars().all()

    return SimulationDetailResponse(
        simulation=_simulation_to_out(simulation),
        results=[
            SimulationResultOut(
                id=str(r.id),
                interaction_id=str(r.interaction_id),
                would_violate=r.would_violate,
                action=r.action,
                violation_message=r.violation_message,
                interaction_summary=r.interaction_summary,
            )
            for r in results
        ],
        total_results=total_results,
        page=page,
        page_size=page_size,
    )
