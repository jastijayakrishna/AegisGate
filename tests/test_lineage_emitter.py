"""Tests for the lineage event emitter."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock

from src.lineage.emitter import LineageEventEmitter, _sha256, _compute_event_hash


class TestComputeEventHash:
    def test_deterministic(self):
        """Same inputs produce the same hash."""
        h1 = _compute_event_hash(None, "pii_scan", 1, "abc", "def", "passed")
        h2 = _compute_event_hash(None, "pii_scan", 1, "abc", "def", "passed")
        assert h1 == h2

    def test_different_inputs_different_hash(self):
        """Different inputs produce different hashes."""
        h1 = _compute_event_hash(None, "pii_scan", 1, "abc", "def", "passed")
        h2 = _compute_event_hash(None, "pii_scan", 1, "abc", "def", "blocked")
        assert h1 != h2


class TestLineageEventEmitter:
    def test_emit_appends_event(self):
        """After calling emit(), the internal events list has one entry."""
        emitter = LineageEventEmitter()
        emitter.emit("injection_detection", input_hash="abc123", status="passed")
        assert len(emitter.events) == 1
        assert emitter.events[0]["stage"] == "injection_detection"
        assert emitter.events[0]["status"] == "passed"

    def test_sequence_numbers_increment(self):
        """Calling emit() three times produces sequence numbers 1, 2, 3."""
        emitter = LineageEventEmitter()
        emitter.emit("injection_detection", input_hash="a", status="passed")
        emitter.emit("pii_scan", input_hash="b", status="passed")
        emitter.emit("classification", input_hash="c", status="passed")
        assert [e["sequence_number"] for e in emitter.events] == [1, 2, 3]

    def test_chain_hash_links(self):
        """The second event's previous_event_hash equals the first event's event_hash."""
        emitter = LineageEventEmitter()
        emitter.emit("injection_detection", input_hash="a", status="passed")
        emitter.emit("pii_scan", input_hash="b", status="passed")
        assert emitter.events[1]["previous_event_hash"] == emitter.events[0]["event_hash"]

    def test_first_event_has_none_previous(self):
        """First event has previous_event_hash=None."""
        emitter = LineageEventEmitter()
        emitter.emit("injection_detection", input_hash="a", status="passed")
        assert emitter.events[0]["previous_event_hash"] is None

    @pytest.mark.asyncio
    async def test_flush_calls_session(self):
        """Mock session, call flush(), verify session.add() and session.flush()."""
        emitter = LineageEventEmitter("test-id")
        emitter.emit("injection_detection", input_hash="a", status="passed")
        emitter.emit("pii_scan", input_hash="b", status="passed")

        mock_session = AsyncMock()
        result = await emitter.flush(mock_session)
        assert mock_session.add.call_count == 2
        mock_session.flush.assert_awaited_once()
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_flush_empty_returns_empty(self):
        """Flush with no events returns empty list."""
        emitter = LineageEventEmitter()
        mock_session = AsyncMock()
        result = await emitter.flush(mock_session)
        assert result == []
        mock_session.add.assert_not_called()
