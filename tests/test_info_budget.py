"""Tests for CAPE Stage 4 — Information Budget Tracker (CIDT Algorithm)."""

from __future__ import annotations

import time

import pytest

from src.pipeline.info_budget import (
    BudgetCheckResult,
    BudgetEntry,
    InfoBudgetTracker,
)


class TestInfoBudgetTracker:
    """Test Cumulative Information Disclosure Tracking."""

    def setup_method(self) -> None:
        self.tracker = InfoBudgetTracker(budget_bits=5.0, ttl_seconds=86400.0)

    # ------------------------------------------------------------------
    # Basic budget tracking
    # ------------------------------------------------------------------

    def test_first_check_allows(self) -> None:
        """First check with low IC should allow."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]
        result = self.tracker.check_and_update(
            context_id="session-1",
            protected_entities=entities,
            quasi_identifier_ics=[1.0],
        )
        assert result.action == "allow"
        assert result.entities_checked == 1
        assert result.entities_exhausted == 0

    def test_budget_tracks_cumulative_bits(self) -> None:
        """Budget should accumulate across multiple turns."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        # Turn 1: add 1.0 bits
        self.tracker.check_and_update("session-1", entities, [1.0])
        remaining = self.tracker.get_remaining_budget("John Smith", "session-1")
        assert remaining == pytest.approx(4.0, abs=0.1)

        # Turn 2: add another 1.0 bits
        self.tracker.check_and_update("session-1", entities, [1.0])
        remaining = self.tracker.get_remaining_budget("John Smith", "session-1")
        assert remaining == pytest.approx(3.0, abs=0.1)

    def test_budget_near_limit_warns(self) -> None:
        """When budget is nearly exhausted, action should be 'warn'."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "Jane Doe"},
        ]

        # Push budget near limit (4.5 out of 5.0 bits used)
        self.tracker.check_and_update("session-1", entities, [4.5])
        result = self.tracker.check_and_update("session-1", entities, [0.0])

        assert result.action == "warn"
        assert result.entities_near_limit >= 1

    def test_budget_exhausted_blocks(self) -> None:
        """When budget is fully exhausted, action should be 'block'."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "Jane Doe"},
        ]

        # Exhaust the budget (6.0 bits > 5.0 budget)
        self.tracker.check_and_update("session-1", entities, [6.0])
        result = self.tracker.check_and_update("session-1", entities, [0.0])

        assert result.action == "block"
        assert result.entities_exhausted >= 1

    # ------------------------------------------------------------------
    # Multi-entity tracking
    # ------------------------------------------------------------------

    def test_multiple_entities_tracked_independently(self) -> None:
        """Each entity should have its own budget."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
            {"entity_type": "PERSON", "redacted_text": "Jane Doe"},
        ]

        self.tracker.check_and_update("session-1", entities, [2.0])

        # Both entities should have been charged equally (2.0 / 2 = 1.0 each)
        remaining_john = self.tracker.get_remaining_budget("John Smith", "session-1")
        remaining_jane = self.tracker.get_remaining_budget("Jane Doe", "session-1")

        assert remaining_john == pytest.approx(4.0, abs=0.1)
        assert remaining_jane == pytest.approx(4.0, abs=0.1)

    # ------------------------------------------------------------------
    # Session isolation
    # ------------------------------------------------------------------

    def test_different_sessions_independent(self) -> None:
        """Budgets in different sessions should be independent."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        self.tracker.check_and_update("session-A", entities, [3.0])
        self.tracker.check_and_update("session-B", entities, [1.0])

        remaining_a = self.tracker.get_remaining_budget("John Smith", "session-A")
        remaining_b = self.tracker.get_remaining_budget("John Smith", "session-B")

        assert remaining_a == pytest.approx(2.0, abs=0.1)
        assert remaining_b == pytest.approx(4.0, abs=0.1)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def test_reset_clears_session(self) -> None:
        """Resetting a session should clear all its budgets."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        self.tracker.check_and_update("session-1", entities, [3.0])
        assert self.tracker.store_size >= 1

        cleared = self.tracker.reset("session-1")
        assert cleared >= 1

        # After reset, budget should be fresh
        remaining = self.tracker.get_remaining_budget("John Smith", "session-1")
        assert remaining == 5.0

    def test_reset_does_not_affect_other_sessions(self) -> None:
        """Resetting one session should not affect another."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        self.tracker.check_and_update("session-A", entities, [2.0])
        self.tracker.check_and_update("session-B", entities, [3.0])

        self.tracker.reset("session-A")

        remaining_a = self.tracker.get_remaining_budget("John Smith", "session-A")
        remaining_b = self.tracker.get_remaining_budget("John Smith", "session-B")

        assert remaining_a == 5.0  # reset
        assert remaining_b == pytest.approx(2.0, abs=0.1)  # untouched

    # ------------------------------------------------------------------
    # TTL expiration
    # ------------------------------------------------------------------

    def test_expired_entries_cleaned_up(self) -> None:
        """Entries beyond TTL should be cleaned up."""
        tracker = InfoBudgetTracker(budget_bits=5.0, ttl_seconds=0.01)  # 10ms TTL

        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]
        tracker.check_and_update("session-1", entities, [2.0])
        assert tracker.store_size >= 1

        # Wait for TTL to expire
        time.sleep(0.05)

        # Next check triggers expiration
        tracker.check_and_update("session-1", entities, [0.5])

        # The old entry should be gone, a new one created
        remaining = tracker.get_remaining_budget("John Smith", "session-1")
        # Should reflect only the 0.5 bits from the new entry
        assert remaining == pytest.approx(4.5, abs=0.1)

    # ------------------------------------------------------------------
    # Disabled tracker
    # ------------------------------------------------------------------

    def test_disabled_tracker_always_allows(self) -> None:
        """Disabled tracker should always allow."""
        tracker = InfoBudgetTracker(enabled=False)
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        result = tracker.check_and_update("session-1", entities, [100.0])
        assert result.action == "allow"
        assert result.entities_exhausted == 0

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_entities(self) -> None:
        """No entities should return clean result."""
        result = self.tracker.check_and_update("session-1", [], [1.0])
        assert result.action == "allow"
        assert result.entities_checked == 0

    def test_empty_ics(self) -> None:
        """No quasi-identifier ICs should add 0 bits."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]
        result = self.tracker.check_and_update("session-1", entities, [])
        assert result.action == "allow"

    def test_entity_without_redacted_text_skipped(self) -> None:
        """Entities with empty redacted_text should be skipped."""
        entities = [
            {"entity_type": "PERSON", "redacted_text": ""},
        ]
        result = self.tracker.check_and_update("session-1", entities, [3.0])
        assert result.action == "allow"

    def test_custom_budget_bits(self) -> None:
        """Custom budget_bits should be respected."""
        tracker = InfoBudgetTracker(budget_bits=2.0)
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        # 2.5 bits exceeds 2.0 budget
        tracker.check_and_update("session-1", entities, [2.5])
        result = tracker.check_and_update("session-1", entities, [0.0])

        assert result.action == "block"

    def test_store_size_reflects_tracked_entities(self) -> None:
        """store_size should match the number of tracked entities."""
        entities_a = [{"entity_type": "PERSON", "redacted_text": "Alice"}]
        entities_b = [{"entity_type": "PERSON", "redacted_text": "Bob"}]

        self.tracker.check_and_update("session-1", entities_a, [1.0])
        assert self.tracker.store_size == 1

        self.tracker.check_and_update("session-1", entities_b, [1.0])
        assert self.tracker.store_size == 2


class TestBudgetEntry:
    """Test BudgetEntry dataclass."""

    def test_remaining_bits_computed(self) -> None:
        """remaining_bits should be budget - cumulative."""
        entry = BudgetEntry(
            entity_hash="abc123",
            context_id="session-1",
            cumulative_bits=3.0,
            budget=5.0,
        )
        assert entry.remaining_bits == 2.0

    def test_remaining_bits_never_negative(self) -> None:
        """remaining_bits should never go below zero."""
        entry = BudgetEntry(
            entity_hash="abc123",
            context_id="session-1",
            cumulative_bits=10.0,
            budget=5.0,
        )
        assert entry.remaining_bits == 0.0

    def test_turn_count_increments(self) -> None:
        """turn_count should reflect number of updates."""
        tracker = InfoBudgetTracker(budget_bits=5.0)
        entities = [{"entity_type": "PERSON", "redacted_text": "Alice"}]

        for _ in range(5):
            tracker.check_and_update("session-1", entities, [0.5])

        result = tracker.check_and_update("session-1", entities, [0.0])
        # Each entity detail should show turn_count
        assert len(result.details) >= 1
        assert result.details[0]["turn_count"] == 6  # 5 + 1 more
