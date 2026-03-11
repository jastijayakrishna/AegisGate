"""Tests for the lineage graph builder."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.lineage.builder import LineageBuilder, _sha256


class TestVerifyChain:
    def test_empty_returns_true(self):
        """Empty list returns True."""
        assert LineageBuilder._verify_chain([]) is True

    def test_valid_chain(self):
        """Create events with correct chain hashes, verify returns True."""
        events = []
        prev_hash = None
        for i, stage in enumerate(["injection_detection", "pii_scan", "classification"], start=1):
            input_hash = _sha256(f"input_{i}")
            output_hash = _sha256(f"output_{i}")
            event_hash = _sha256("|".join([
                prev_hash or "genesis", stage, str(i), input_hash, output_hash, "passed"
            ]))
            event = MagicMock()
            event.id = f"event-{i}"
            event.stage = stage
            event.sequence_number = i
            event.input_hash = input_hash
            event.output_hash = output_hash
            event.status = "passed"
            event.event_hash = event_hash
            events.append(event)
            prev_hash = event_hash

        assert LineageBuilder._verify_chain(events) is True

    def test_tampered_hash_returns_false(self):
        """Modify one event's hash, verify returns False."""
        input_hash = _sha256("input_1")
        output_hash = _sha256("output_1")
        event_hash = _sha256("|".join([
            "genesis", "injection_detection", "1", input_hash, output_hash, "passed"
        ]))

        event = MagicMock()
        event.id = "event-1"
        event.stage = "injection_detection"
        event.sequence_number = 1
        event.input_hash = input_hash
        event.output_hash = output_hash
        event.status = "passed"
        event.event_hash = "tampered_hash_value"

        assert LineageBuilder._verify_chain([event]) is False

    def test_chain_with_none_output(self):
        """Events with None output_hash should still verify correctly."""
        input_hash = _sha256("input_1")
        event_hash = _sha256("|".join([
            "genesis", "injection_detection", "1", input_hash, "none", "blocked"
        ]))

        event = MagicMock()
        event.id = "event-1"
        event.stage = "injection_detection"
        event.sequence_number = 1
        event.input_hash = input_hash
        event.output_hash = None
        event.status = "blocked"
        event.event_hash = event_hash

        assert LineageBuilder._verify_chain([event]) is True

    def test_single_event_valid(self):
        """A single correctly-hashed event verifies."""
        input_hash = _sha256("test")
        output_hash = _sha256("test_out")
        event_hash = _sha256("|".join([
            "genesis", "pii_scan", "1", input_hash, output_hash, "passed"
        ]))
        event = MagicMock()
        event.id = "e1"
        event.stage = "pii_scan"
        event.sequence_number = 1
        event.input_hash = input_hash
        event.output_hash = output_hash
        event.status = "passed"
        event.event_hash = event_hash

        assert LineageBuilder._verify_chain([event]) is True
