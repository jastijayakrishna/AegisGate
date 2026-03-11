"""
Policy simulation engine.

Evaluates hypothetical policies against historical interactions
to compute impact statistics without affecting live traffic.
"""

from __future__ import annotations

import logging
import uuid as uuid_mod
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db_models import Interaction, PolicySimulation, SimulationResult
from src.models.schemas import (
    CategoryMatch,
    ClassificationResult,
    InjectionDetectionResult,
    PIIEntity,
    PIIScanResult,
    PatternMatch,
    PolicyViolation,
)
from src.pipeline.policy_engine import PolicyEngine

logger = logging.getLogger("aegisgate.simulation")

_DEFAULT_BATCH_SIZE = 500


class PolicySimulationEngine:
    """
    Evaluates a proposed policy against stored historical interactions.

    Works in batches to avoid loading the entire interactions table into
    memory. Updates the PolicySimulation record with aggregate statistics.
    """

    def __init__(self, batch_size: int = _DEFAULT_BATCH_SIZE) -> None:
        self._batch_size = batch_size
        self._engine = PolicyEngine()

    async def run_simulation(
        self,
        session: AsyncSession,
        simulation_id: str,
    ) -> PolicySimulation:
        """
        Execute a simulation. Updates the simulation record in-place.

        The simulation row must already exist with status='pending'.
        """
        sim_uuid = uuid_mod.UUID(simulation_id) if isinstance(simulation_id, str) else simulation_id
        sim_q = await session.execute(
            select(PolicySimulation)
            .where(PolicySimulation.id == sim_uuid)
        )
        simulation = sim_q.scalar_one_or_none()
        if simulation is None:
            raise ValueError(f"Simulation {simulation_id} not found")

        simulation.status = "running"
        await session.flush()

        try:
            # Build the policy dict for _evaluate_single
            proposed = simulation.proposed_policy
            policy_dict = {
                "id": str(simulation.id),
                "name": simulation.name,
                "rule_type": proposed["rule_type"],
                "rule_config": proposed["rule_config"],
                "action": proposed.get("action", "block"),
                "priority": proposed.get("priority", 100),
            }

            # Build query with optional filters
            query = select(Interaction).order_by(Interaction.timestamp)
            filters = simulation.filter_criteria or {}
            if filters.get("provider"):
                query = query.where(Interaction.provider == filters["provider"])
            if filters.get("model"):
                query = query.where(Interaction.model == filters["model"])
            if filters.get("date_from"):
                query = query.where(
                    Interaction.timestamp >= datetime.fromisoformat(filters["date_from"])
                )
            if filters.get("date_to"):
                query = query.where(
                    Interaction.timestamp <= datetime.fromisoformat(filters["date_to"])
                )
            if filters.get("risk_level"):
                query = query.where(
                    Interaction.risk_classification == filters["risk_level"]
                )

            # Count total
            count_q = select(func.count()).select_from(query.subquery())
            total_result = await session.execute(count_q)
            total = total_result.scalar() or 0

            simulation.total_interactions = total

            # Process in batches
            would_block = 0
            would_warn = 0
            would_allow = 0
            offset = 0

            while offset < total:
                batch_q = query.offset(offset).limit(self._batch_size)
                batch_result = await session.execute(batch_q)
                interactions = batch_result.scalars().all()

                for interaction in interactions:
                    violation = self._evaluate_interaction(policy_dict, interaction)

                    if violation is not None:
                        action = violation.action
                        if action == "block":
                            would_block += 1
                        else:
                            would_warn += 1
                    else:
                        action = "allow"
                        would_allow += 1

                    sim_result = SimulationResult(
                        simulation_id=str(simulation.id),
                        interaction_id=str(interaction.id),
                        would_violate=violation is not None,
                        action=action if violation else "allow",
                        violation_message=violation.message if violation else None,
                        interaction_summary={
                            "provider": interaction.provider,
                            "model": interaction.model,
                            "risk_classification": interaction.risk_classification,
                            "pii_detected": interaction.pii_detected,
                            "injection_detected": interaction.injection_detected,
                            "timestamp": interaction.timestamp.isoformat(),
                        },
                    )
                    session.add(sim_result)

                await session.flush()
                offset += self._batch_size

            # Update simulation with final stats
            simulation.would_block = would_block
            simulation.would_warn = would_warn
            simulation.would_allow = would_allow
            simulation.impact_percentage = (
                ((would_block + would_warn) / total * 100)
                if total > 0 else 0.0
            )
            simulation.status = "completed"
            simulation.completed_at = datetime.now(UTC)
            await session.flush()

            logger.info(
                "Simulation %s completed: %d total, %d block, %d warn, %d allow",
                simulation_id, total, would_block, would_warn, would_allow,
            )
            return simulation

        except Exception as e:
            simulation.status = "failed"
            simulation.error_message = str(e)
            await session.flush()
            logger.exception("Simulation %s failed", simulation_id)
            raise

    def _evaluate_interaction(
        self,
        policy_dict: dict[str, Any],
        interaction: Interaction,
    ) -> PolicyViolation | None:
        """
        Evaluate a single historical interaction against the proposed policy.

        Reconstructs the pipeline result schemas from the stored JSON columns
        on the Interaction record, then delegates to PolicyEngine._evaluate_single().
        """
        # Reconstruct PIIScanResult
        pii_result = None
        if interaction.pii_detected:
            pii_result = PIIScanResult(
                has_pii=True,
                entities=[
                    PIIEntity(entity_type=t, start=0, end=0, score=1.0)
                    for t in (interaction.pii_types_found or [])
                ],
                entity_counts={
                    t: 1 for t in (interaction.pii_types_found or [])
                },
                action_taken=interaction.pii_action_taken,
            )

        # Reconstruct ClassificationResult
        classification_result = None
        if interaction.prompt_categories:
            classification_result = ClassificationResult(
                categories=[
                    CategoryMatch(
                        category=cat,
                        confidence=0.5,
                        matched_indicators=[],
                        indicator_count=0,
                    )
                    for cat in interaction.prompt_categories
                ],
                primary_category=(
                    interaction.prompt_categories[0]
                    if interaction.prompt_categories
                    else "general"
                ),
                risk_score=interaction.prompt_risk_score or 0.0,
            )

        # Reconstruct InjectionDetectionResult
        injection_result = None
        if interaction.injection_detected:
            patterns = interaction.injection_patterns or []
            injection_result = InjectionDetectionResult(
                detected=True,
                severity=(
                    "high"
                    if interaction.risk_classification == "critical"
                    else "medium"
                ),
                patterns_matched=[
                    PatternMatch(
                        category=p.get("category", "unknown"),
                        pattern=p.get("pattern", ""),
                        matched_text="",
                        position=0,
                        confidence=p.get("confidence", 0.5),
                    )
                    for p in patterns
                ],
                recommended_action=interaction.injection_action_taken or "allow",
            )

        return self._engine._evaluate_single(
            policy_dict,
            provider=interaction.provider,
            model=interaction.model,
            prompt_text="",  # Raw text not stored (only hashes)
            prompt_token_count=interaction.prompt_token_count,
            pii_result=pii_result,
            classification_result=classification_result,
            injection_result=injection_result,
        )
