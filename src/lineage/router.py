"""
Lineage API endpoints.

Provides access to the data lineage graph for individual interactions
and aggregated data-flow statistics across the pipeline.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.database import get_session
from src.lineage.builder import LineageBuilder
from src.models.db_models import LineageEvent
from src.models.schemas import (
    DataFlowAggregateResponse,
    DataFlowAggregation,
    LineageEdgeOut,
    LineageEventOut,
    LineageGraphResponse,
    LineageNodeOut,
)

router = APIRouter(prefix="/lineage", tags=["lineage"])


@router.get(
    "/interactions/{interaction_id}",
    response_model=LineageGraphResponse,
)
async def get_interaction_lineage(
    interaction_id: str,
    session: AsyncSession = Depends(get_session),
) -> LineageGraphResponse:
    """Return the full lineage graph for a single interaction."""
    builder = LineageBuilder()
    graph = await builder.build_graph(session, interaction_id)

    nodes = [
        LineageNodeOut(
            id=str(n.id),
            node_type=n.node_type,
            stage=n.stage,
            label=n.label,
            status=n.status,
            metadata=n.metadata_,
        )
        for n in graph["nodes"]
    ]

    edges = [
        LineageEdgeOut(
            id=str(e.id),
            source_node_id=str(e.source_node_id),
            target_node_id=str(e.target_node_id),
            edge_type=e.edge_type,
            metadata=e.metadata_,
        )
        for e in graph["edges"]
    ]

    events = [
        LineageEventOut(
            id=str(ev.id),
            interaction_id=str(ev.interaction_id),
            stage=ev.stage,
            sequence_number=ev.sequence_number,
            timestamp=ev.timestamp,
            duration_ms=ev.duration_ms,
            input_hash=ev.input_hash,
            output_hash=ev.output_hash,
            status=ev.status,
            details=ev.details,
            event_hash=ev.event_hash,
        )
        for ev in graph["events"]
    ]

    return LineageGraphResponse(
        interaction_id=interaction_id,
        nodes=nodes,
        edges=edges,
        events=events,
        chain_valid=graph["chain_valid"],
    )


@router.get(
    "/data-flow",
    response_model=DataFlowAggregateResponse,
)
async def get_data_flow(
    days: int = Query(30, ge=1, le=365),
    provider: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> DataFlowAggregateResponse:
    """
    Aggregated data-flow statistics across all interactions.

    Returns per-stage counts of passed/blocked/modified events
    over the specified time period.
    """
    period_end = datetime.now(UTC)
    period_start = period_end - timedelta(days=days)

    query = (
        select(
            LineageEvent.stage,
            func.count(LineageEvent.id).label("total"),
            func.sum(case((LineageEvent.status == "passed", 1), else_=0)).label("passed"),
            func.sum(case((LineageEvent.status == "blocked", 1), else_=0)).label("blocked"),
            func.sum(case((LineageEvent.status == "modified", 1), else_=0)).label("modified"),
            func.avg(LineageEvent.duration_ms).label("avg_duration_ms"),
        )
        .where(LineageEvent.timestamp >= period_start)
        .where(LineageEvent.timestamp <= period_end)
        .group_by(LineageEvent.stage)
    )

    if provider:
        # Join with interactions to filter by provider would require a join.
        # For MVP, filter by stage (all stages are per-interaction, not per-provider).
        # This filter is a placeholder that can be enhanced later.
        pass

    result = await session.execute(query)
    rows = result.all()

    # Count unique interactions in the period
    interaction_count_q = await session.execute(
        select(func.count(func.distinct(LineageEvent.interaction_id)))
        .where(LineageEvent.timestamp >= period_start)
        .where(LineageEvent.timestamp <= period_end)
    )
    total_interactions = interaction_count_q.scalar() or 0

    stages = [
        DataFlowAggregation(
            stage=row.stage,
            total_events=row.total,
            passed=row.passed or 0,
            blocked=row.blocked or 0,
            modified=row.modified or 0,
            avg_duration_ms=round(row.avg_duration_ms, 2) if row.avg_duration_ms else None,
        )
        for row in rows
    ]

    return DataFlowAggregateResponse(
        period_start=period_start,
        period_end=period_end,
        total_interactions=total_interactions,
        stages=stages,
    )
