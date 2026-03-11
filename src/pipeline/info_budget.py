"""
CAPE Stage 4 — Information Budget Tracker (PROPRIETARY).

Cumulative Information Disclosure Tracking (CIDT): Tracks how much
identifying information about each protected entity has been disclosed
across multiple turns/requests within a session.

The problem: An attacker asks innocent questions across 10 turns, each
revealing a small piece of context. After 10 turns, they have enough
to re-identify. No competitor tracks cross-turn information disclosure.

Algorithm:
  1. Each entity gets an information budget B (default: 5.0 bits)
  2. Per turn: compute IC of quasi-identifiers near each entity
  3. Update cumulative: I_total += I_turn
  4. If B_remaining < 1.0: apply maximum perturbation
  5. If B_remaining <= 0: block further disclosure

Budget state is stored in-memory with configurable TTL (24h default).
For persistent storage across restarts, use database backend.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Literal

from src.pipeline.frequency_tables import compute_information_content

logger = logging.getLogger("aegisgate.cape.info_budget")


# ---------------------------------------------------------------------------
# Budget entry
# ---------------------------------------------------------------------------

@dataclass
class BudgetEntry:
    """Tracks cumulative information disclosure for one entity."""
    entity_hash: str            # SHA256(entity_value) — never store plaintext
    context_id: str             # session/conversation identifier
    cumulative_bits: float = 0.0
    turn_count: int = 0
    created_at: float = 0.0    # time.time()
    updated_at: float = 0.0

    @property
    def remaining_bits(self) -> float:
        return max(0.0, self.budget - self.cumulative_bits)

    budget: float = 5.0  # max bits allowed


@dataclass
class BudgetCheckResult:
    """Result of a budget check for all entities in a turn."""
    entities_checked: int = 0
    entities_near_limit: int = 0     # remaining < 1.0 bit
    entities_exhausted: int = 0      # remaining <= 0
    action: Literal["allow", "warn", "block"] = "allow"
    details: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# In-memory budget store
# ---------------------------------------------------------------------------


class InfoBudgetTracker:
    """
    Tracks cumulative information disclosure across turns.

    Uses in-memory storage with TTL-based expiration. For production
    deployments requiring persistence across restarts, this can be
    backed by the database (cape_info_budgets table).
    """

    def __init__(
        self,
        budget_bits: float = 5.0,
        ttl_seconds: float = 86400.0,  # 24 hours
        enabled: bool = True,
    ) -> None:
        self._budget_bits = budget_bits
        self._ttl = ttl_seconds
        self._enabled = enabled
        self._store: dict[str, BudgetEntry] = {}

    def check_and_update(
        self,
        context_id: str,
        protected_entities: list[dict],
        quasi_identifier_ics: list[float],
    ) -> BudgetCheckResult:
        """
        Check and update information budgets for entities in this turn.

        Parameters
        ----------
        context_id : str
            Session/conversation identifier.
        protected_entities : list[dict]
            Entities with entity_type, start, end, and redacted_text.
        quasi_identifier_ics : list[float]
            Information content (bits) of each quasi-identifier found
            in this turn's text.

        Returns
        -------
        BudgetCheckResult
        """
        result = BudgetCheckResult(entities_checked=len(protected_entities))

        if not self._enabled or not protected_entities:
            return result

        # Expire old entries
        self._expire()

        # Total IC for this turn (split equally across all entities for fairness)
        turn_ic = sum(quasi_identifier_ics) / max(1, len(protected_entities))

        now = time.time()

        for ent in protected_entities:
            entity_value = ent.get("redacted_text", "")
            if not entity_value:
                continue

            # Create deterministic key (never store plaintext PII)
            key = self._make_key(entity_value, context_id)

            # Get or create budget entry
            entry = self._store.get(key)
            if entry is None:
                entry = BudgetEntry(
                    entity_hash=hashlib.sha256(entity_value.encode()).hexdigest()[:16],
                    context_id=context_id,
                    budget=self._budget_bits,
                    created_at=now,
                    updated_at=now,
                )
                self._store[key] = entry

            # Update cumulative bits
            entry.cumulative_bits += turn_ic
            entry.turn_count += 1
            entry.updated_at = now

            remaining = entry.remaining_bits

            detail = {
                "entity_hash": entry.entity_hash,
                "cumulative_bits": round(entry.cumulative_bits, 2),
                "remaining_bits": round(remaining, 2),
                "turn_count": entry.turn_count,
                "turn_ic_added": round(turn_ic, 2),
            }

            if remaining <= 0:
                result.entities_exhausted += 1
                detail["status"] = "exhausted"
                logger.warning(
                    "Information budget EXHAUSTED for entity %s "
                    "(cumulative=%.1f bits, budget=%.1f bits, turns=%d)",
                    entry.entity_hash, entry.cumulative_bits,
                    entry.budget, entry.turn_count,
                )
            elif remaining < 1.0:
                result.entities_near_limit += 1
                detail["status"] = "near_limit"
                logger.warning(
                    "Information budget nearly exhausted for entity %s "
                    "(remaining=%.1f bits, turns=%d)",
                    entry.entity_hash, remaining, entry.turn_count,
                )
            else:
                detail["status"] = "ok"

            result.details.append(detail)

        # Determine overall action
        if result.entities_exhausted > 0:
            result.action = "block"
        elif result.entities_near_limit > 0:
            result.action = "warn"
        else:
            result.action = "allow"

        return result

    def get_remaining_budget(self, entity_value: str, context_id: str) -> float:
        """Get remaining bits for an entity in a context."""
        key = self._make_key(entity_value, context_id)
        entry = self._store.get(key)
        if entry is None:
            return self._budget_bits
        return entry.remaining_bits

    def reset(self, context_id: str) -> int:
        """Reset all budgets for a context. Returns number of entries cleared."""
        to_remove = [k for k, v in self._store.items() if v.context_id == context_id]
        for k in to_remove:
            del self._store[k]
        return len(to_remove)

    def _expire(self) -> None:
        """Remove expired entries."""
        now = time.time()
        cutoff = now - self._ttl
        expired = [k for k, v in self._store.items() if v.updated_at < cutoff]
        for k in expired:
            del self._store[k]

    @staticmethod
    def _make_key(entity_value: str, context_id: str) -> str:
        """Create a deterministic key from entity value + context."""
        raw = f"{entity_value}::{context_id}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @property
    def store_size(self) -> int:
        """Number of tracked entities."""
        return len(self._store)
