"""
Lightweight lineage event emitter.

Emits structured lineage events at each pipeline stage. Events are
buffered per-interaction and flushed in a single batch after the
interaction is logged, so the critical path adds minimal latency.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db_models import LineageEvent

logger = logging.getLogger("aegisgate.lineage")


def _sha256(value: str) -> str:
    """Compute SHA-256 hex digest of a string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _compute_event_hash(
    previous_hash: str | None,
    stage: str,
    sequence_number: int,
    input_hash: str,
    output_hash: str | None,
    status: str,
) -> str:
    """Compute chain hash for tamper detection."""
    parts = [
        previous_hash or "genesis",
        stage,
        str(sequence_number),
        input_hash,
        output_hash or "none",
        status,
    ]
    return _sha256("|".join(parts))


class LineageEventEmitter:
    """
    Buffers lineage events for a single interaction, then flushes them
    all in one batch to the database.

    Usage in proxy_request()::

        emitter = LineageEventEmitter(interaction_id="pending")
        emitter.emit("injection_detection", input_hash=..., status=...)
        emitter.emit("pii_scan", input_hash=..., status=...)
        ...
        emitter.set_interaction_id(str(interaction.id))
        await emitter.flush(session)
    """

    def __init__(self, interaction_id: str = "pending") -> None:
        self._interaction_id = interaction_id
        self._events: list[dict[str, Any]] = []
        self._sequence = 0
        self._last_hash: str | None = None

    def set_interaction_id(self, interaction_id: str) -> None:
        """Set the real interaction ID after the Interaction record is created."""
        self._interaction_id = interaction_id

    def emit(
        self,
        stage: str,
        *,
        input_hash: str,
        output_hash: str | None = None,
        status: str = "passed",
        duration_ms: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Record a lineage event. Does NOT touch the database.
        Call flush() after all events are recorded.
        """
        self._sequence += 1
        event_hash = _compute_event_hash(
            self._last_hash, stage, self._sequence,
            input_hash, output_hash, status,
        )
        self._events.append({
            "interaction_id": self._interaction_id,
            "stage": stage,
            "sequence_number": self._sequence,
            "timestamp": datetime.now(UTC),
            "duration_ms": duration_ms,
            "input_hash": input_hash,
            "output_hash": output_hash,
            "status": status,
            "details": details,
            "previous_event_hash": self._last_hash,
            "event_hash": event_hash,
        })
        self._last_hash = event_hash

    async def flush(self, session: AsyncSession) -> list[LineageEvent]:
        """Persist all buffered events in a single batch."""
        if not self._events:
            return []

        db_events = []
        for evt in self._events:
            # Update interaction_id in case it was set after emit()
            evt["interaction_id"] = self._interaction_id
            db_event = LineageEvent(**evt)
            session.add(db_event)
            db_events.append(db_event)

        await session.flush()
        logger.debug(
            "Flushed %d lineage events for interaction %s",
            len(db_events), self._interaction_id,
        )
        return db_events

    @property
    def events(self) -> list[dict[str, Any]]:
        """Return buffered events (for testing)."""
        return list(self._events)
