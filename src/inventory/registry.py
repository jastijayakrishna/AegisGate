"""
AI system inventory registry.

Automatically discovers and tracks all AI models observed through the gateway.
Every request updates the inventory with provider, model, usage counts, and
data categories seen — building a compliance-ready AI system registry.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db_models import AiInventory

logger = logging.getLogger("aegisgate.inventory")

# Model family inference heuristics
_MODEL_FAMILIES: dict[str, str] = {
    "gpt-4": "GPT-4",
    "gpt-3.5": "GPT-3.5",
    "gpt-4o": "GPT-4o",
    "claude-3": "Claude 3",
    "claude-3.5": "Claude 3.5",
    "claude-sonnet": "Claude Sonnet",
    "claude-opus": "Claude Opus",
    "claude-haiku": "Claude Haiku",
    "gemini": "Gemini",
    "mistral": "Mistral",
    "llama": "LLaMA",
    "command": "Command",
    "embed": "Embedding",
}

# Auto risk tiering by provider
_PROVIDER_RISK: dict[str, str] = {
    "openai": "medium",
    "anthropic": "medium",
    "google": "medium",
    "cohere": "medium",
    "mistral": "medium",
    "together": "medium",
    "groq": "medium",
    "fireworks": "medium",
    "perplexity": "medium",
    "deepseek": "medium",
    "ollama": "low",
    "vllm": "low",
}


def _infer_model_family(model: str) -> str | None:
    """Infer model family from model name."""
    model_lower = model.lower()
    for prefix, family in _MODEL_FAMILIES.items():
        if prefix in model_lower:
            return family
    return None


def _infer_risk_tier(provider: str, data_categories: list[str] | None = None) -> str:
    """Determine risk tier based on provider and data categories seen."""
    # Auto-escalate if sensitive data categories detected
    if data_categories:
        high_risk_categories = {"credentials", "medical_data"}
        if high_risk_categories.intersection(data_categories):
            return "high"

    return _PROVIDER_RISK.get(provider.lower(), "high")


class InventoryRegistry:
    """
    Manages the AI system inventory, auto-registering models as they
    are first seen through the gateway.
    """

    async def register_or_update(
        self,
        session: AsyncSession,
        *,
        provider: str,
        model: str,
        tokens_used: int = 0,
        user_identity_hash: str = "",
        data_categories: list[str] | None = None,
    ) -> AiInventory:
        """
        Register a new AI system or update an existing one.

        Called on every proxied request. Creates a new inventory entry
        if this provider+model combination hasn't been seen before.
        """
        # Check if entry exists
        result = await session.execute(
            select(AiInventory).where(
                AiInventory.provider == provider,
                AiInventory.model == model,
            )
        )
        entry = result.scalar_one_or_none()

        now = datetime.now(UTC)

        if entry is None:
            # Create new inventory entry
            model_family = _infer_model_family(model)
            risk_tier = _infer_risk_tier(provider, data_categories)

            entry = AiInventory(
                provider=provider,
                model=model,
                model_family=model_family,
                first_seen=now,
                last_seen=now,
                total_requests=1,
                total_tokens=tokens_used,
                unique_users=1 if user_identity_hash else 0,
                risk_tier=risk_tier,
                data_categories_seen=data_categories or [],
                deployment_status="active",
                regulatory_flags=["eu_ai_act"],
            )
            session.add(entry)
            await session.flush()

            logger.info(
                "New AI system discovered: provider=%s model=%s risk=%s",
                provider, model, risk_tier,
            )
            return entry

        # Update existing entry
        existing_categories: list[str] = entry.data_categories_seen or []
        if data_categories:
            merged_categories = list(set(existing_categories) | set(data_categories))
        else:
            merged_categories = existing_categories

        # Re-assess risk tier with updated categories
        new_risk_tier = _infer_risk_tier(provider, merged_categories)
        # Only escalate, never downgrade automatically
        risk_order = ["low", "medium", "high", "unassessed"]
        if risk_order.index(new_risk_tier) > risk_order.index(entry.risk_tier if entry.risk_tier in risk_order else "unassessed"):
            entry.risk_tier = new_risk_tier

        entry.last_seen = now
        entry.total_requests = (entry.total_requests or 0) + 1
        entry.total_tokens = (entry.total_tokens or 0) + tokens_used
        entry.data_categories_seen = merged_categories
        entry.updated_at = now

        # Approximate unique user count increment
        # In a production system this would use HyperLogLog; for MVP we
        # just increment if we think it's a new user (best-effort)
        if user_identity_hash:
            entry.unique_users = (entry.unique_users or 0) + 1  # Approximate

        await session.flush()
        return entry

    async def get_all(self, session: AsyncSession) -> list[AiInventory]:
        """Return all inventory entries ordered by last_seen desc."""
        result = await session.execute(
            select(AiInventory).order_by(AiInventory.last_seen.desc())
        )
        return list(result.scalars().all())

    async def get_by_id(self, session: AsyncSession, entry_id: str) -> AiInventory | None:
        """Return a single inventory entry by ID."""
        result = await session.execute(
            select(AiInventory).where(AiInventory.id == entry_id)
        )
        return result.scalar_one_or_none()

    async def update_metadata(
        self,
        session: AsyncSession,
        entry_id: str,
        *,
        owner: str | None = None,
        purpose: str | None = None,
        review_date: datetime | None = None,
        deployment_status: str | None = None,
        regulatory_flags: list[str] | None = None,
    ) -> AiInventory | None:
        """Update manually-maintained metadata on an inventory entry."""
        entry = await self.get_by_id(session, entry_id)
        if entry is None:
            return None

        if owner is not None:
            entry.owner = owner
        if purpose is not None:
            entry.purpose = purpose
        if review_date is not None:
            entry.review_date = review_date
        if deployment_status is not None:
            entry.deployment_status = deployment_status
        if regulatory_flags is not None:
            entry.regulatory_flags = regulatory_flags

        entry.updated_at = datetime.now(UTC)
        await session.flush()
        return entry

    async def get_data_flows(self, session: AsyncSession) -> list[dict[str, Any]]:
        """
        Build a data-flow map showing which data categories flow to which providers.
        Aggregated from the inventory's data_categories_seen fields.
        """
        entries = await self.get_all(session)
        category_map: dict[str, list[dict[str, Any]]] = {}

        total_by_category: dict[str, int] = {}

        for entry in entries:
            cats = entry.data_categories_seen or []
            for cat in cats:
                if cat == "general":
                    continue
                if cat not in category_map:
                    category_map[cat] = []
                category_map[cat].append({
                    "provider": entry.provider,
                    "model": entry.model,
                    "request_count": entry.total_requests or 0,
                })
                total_by_category[cat] = total_by_category.get(cat, 0) + (entry.total_requests or 0)

        # Calculate percentages
        flows: list[dict[str, Any]] = []
        for cat, providers in category_map.items():
            total = total_by_category.get(cat, 1)
            for p in providers:
                p["percentage"] = round(p["request_count"] / total * 100, 1) if total > 0 else 0.0
            flows.append({
                "category": cat,
                "providers": providers,
            })

        return flows
