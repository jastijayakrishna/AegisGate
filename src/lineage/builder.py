"""
Lineage graph builder.

Constructs a directed acyclic graph from lineage events for a given
interaction. Used by the lineage API to return visual graph data.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db_models import LineageEdge, LineageEvent, LineageNode

logger = logging.getLogger("aegisgate.lineage")


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# Human-readable labels for pipeline stages
_STAGE_LABELS: dict[str, str] = {
    "request_received": "Request Received",
    "injection_detection": "Injection Detection",
    "pii_scan": "PII Scanner",
    "classification": "Prompt Classifier",
    "shadow_ai": "Shadow AI Detector",
    "policy_eval": "Policy Engine",
    "upstream_forward": "Upstream Forward",
    "response_received": "Response Received",
}


class LineageBuilder:
    """
    Builds and persists a lineage graph from raw lineage events.

    Also provides verification of the chain hash for tamper detection.
    """

    async def build_graph(
        self,
        session: AsyncSession,
        interaction_id: str,
    ) -> dict[str, Any]:
        """
        Build the lineage graph for an interaction.

        If nodes/edges already exist, return them. Otherwise, construct
        from events and persist.
        """
        # Check for existing graph
        existing_nodes_q = await session.execute(
            select(LineageNode)
            .where(LineageNode.interaction_id == interaction_id)
            .order_by(LineageNode.created_at)
        )
        existing_nodes = list(existing_nodes_q.scalars().all())

        if existing_nodes:
            edges_q = await session.execute(
                select(LineageEdge)
                .where(LineageEdge.interaction_id == interaction_id)
            )
            edges = list(edges_q.scalars().all())

            events_q = await session.execute(
                select(LineageEvent)
                .where(LineageEvent.interaction_id == interaction_id)
                .order_by(LineageEvent.sequence_number)
            )
            events = list(events_q.scalars().all())

            return {
                "interaction_id": interaction_id,
                "nodes": existing_nodes,
                "edges": edges,
                "events": events,
                "chain_valid": self._verify_chain(events),
            }

        # Build from events
        events_q = await session.execute(
            select(LineageEvent)
            .where(LineageEvent.interaction_id == interaction_id)
            .order_by(LineageEvent.sequence_number)
        )
        events = list(events_q.scalars().all())

        if not events:
            return {
                "interaction_id": interaction_id,
                "nodes": [],
                "edges": [],
                "events": [],
                "chain_valid": True,
            }

        # Create nodes
        nodes: list[LineageNode] = []

        # Add "request_received" source node
        request_node = LineageNode(
            interaction_id=interaction_id,
            node_type="data_source",
            stage="request_received",
            label="Request Received",
            status="passed",
        )
        session.add(request_node)
        nodes.append(request_node)

        stage_nodes: dict[str, LineageNode] = {}
        for event in events:
            node = LineageNode(
                interaction_id=interaction_id,
                node_type="processing_stage",
                stage=event.stage,
                label=_STAGE_LABELS.get(event.stage, event.stage),
                status=event.status,
                metadata_=event.details,
            )
            session.add(node)
            nodes.append(node)
            stage_nodes[event.stage] = node

        await session.flush()  # Assign UUIDs

        # Create edges: linear chain in sequence order
        edges: list[LineageEdge] = []
        prev_node = request_node
        for event in events:
            target_node = stage_nodes[event.stage]
            edge_type = "blocks" if event.status == "blocked" else "data_flow"
            edge = LineageEdge(
                interaction_id=interaction_id,
                source_node_id=str(prev_node.id),
                target_node_id=str(target_node.id),
                edge_type=edge_type,
            )
            session.add(edge)
            edges.append(edge)
            prev_node = target_node

        await session.flush()

        return {
            "interaction_id": interaction_id,
            "nodes": nodes,
            "edges": edges,
            "events": events,
            "chain_valid": self._verify_chain(events),
        }

    @staticmethod
    def _verify_chain(events: list[LineageEvent]) -> bool:
        """Verify the chain hash integrity of a sequence of events."""
        if not events:
            return True

        prev_hash: str | None = None
        for event in events:
            expected = _sha256("|".join([
                prev_hash or "genesis",
                event.stage,
                str(event.sequence_number),
                event.input_hash,
                event.output_hash or "none",
                event.status,
            ]))
            if event.event_hash != expected:
                logger.warning(
                    "Chain hash mismatch at event %s (seq %d)",
                    event.id, event.sequence_number,
                )
                return False
            prev_hash = event.event_hash
        return True
