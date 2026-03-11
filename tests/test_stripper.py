"""Tests for the PII Stripper."""

from __future__ import annotations

import pytest

from src.pipeline.stripper import PIIStripper, StripResult


class TestPIIStripper:
    """Test PII stripping (removal with generic descriptions)."""

    def setup_method(self) -> None:
        self.stripper = PIIStripper()

    # ------------------------------------------------------------------
    # Basic stripping
    # ------------------------------------------------------------------

    def test_strips_person_name(self) -> None:
        text = "Patient John Smith was admitted."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "redacted_text": "John Smith"},
        ]
        result = self.stripper.strip(text, entities)
        assert "John Smith" not in result.text
        assert "a person" in result.text
        assert result.count == 1

    def test_strips_ssn(self) -> None:
        text = "SSN: 123-45-6789."
        entities = [
            {"entity_type": "US_SSN", "start": 5, "end": 16, "redacted_text": "123-45-6789"},
        ]
        result = self.stripper.strip(text, entities)
        assert "123-45-6789" not in result.text
        assert "[REDACTED]" in result.text

    def test_strips_email(self) -> None:
        text = "Email: john@example.com."
        entities = [
            {"entity_type": "EMAIL_ADDRESS", "start": 7, "end": 23, "redacted_text": "john@example.com"},
        ]
        result = self.stripper.strip(text, entities)
        assert "john@example.com" not in result.text
        assert "[email]" in result.text

    def test_strips_phone(self) -> None:
        text = "Call 555-123-4567."
        entities = [
            {"entity_type": "PHONE_NUMBER", "start": 5, "end": 17, "redacted_text": "555-123-4567"},
        ]
        result = self.stripper.strip(text, entities)
        assert "555-123-4567" not in result.text
        assert "[phone]" in result.text

    def test_strips_credit_card(self) -> None:
        text = "Card: 4111-1111-1111-1111."
        entities = [
            {"entity_type": "CREDIT_CARD", "start": 6, "end": 25, "redacted_text": "4111-1111-1111-1111"},
        ]
        result = self.stripper.strip(text, entities)
        assert "4111" not in result.text
        assert "[REDACTED]" in result.text

    # ------------------------------------------------------------------
    # Multiple entities
    # ------------------------------------------------------------------

    def test_strips_multiple_entities(self) -> None:
        text = "John Smith (SSN: 123-45-6789) email john@test.com."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "redacted_text": "John Smith"},
            {"entity_type": "US_SSN", "start": 17, "end": 28, "redacted_text": "123-45-6789"},
            {"entity_type": "EMAIL_ADDRESS", "start": 36, "end": 49, "redacted_text": "john@test.com"},
        ]
        result = self.stripper.strip(text, entities)
        assert "John Smith" not in result.text
        assert "123-45-6789" not in result.text
        assert "john@test.com" not in result.text
        assert result.count == 3

    def test_second_person_uses_another(self) -> None:
        text = "John Smith met Jane Doe at the park."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "redacted_text": "John Smith"},
            {"entity_type": "PERSON", "start": 15, "end": 23, "redacted_text": "Jane Doe"},
        ]
        result = self.stripper.strip(text, entities)
        assert "a person" in result.text
        assert "another person" in result.text

    # ------------------------------------------------------------------
    # No entities
    # ------------------------------------------------------------------

    def test_no_entities_returns_unchanged(self) -> None:
        text = "The weather is nice today."
        result = self.stripper.strip(text, [])
        assert result.text == text
        assert result.count == 0

    # ------------------------------------------------------------------
    # Audit trail
    # ------------------------------------------------------------------

    def test_audit_trail_records_entities(self) -> None:
        text = "Patient John Smith, SSN 123-45-6789."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "redacted_text": "John Smith"},
            {"entity_type": "US_SSN", "start": 24, "end": 35, "redacted_text": "123-45-6789"},
        ]
        result = self.stripper.strip(text, entities)
        assert result.count == 2
        types = [e.entity_type for e in result.entities_stripped]
        assert "PERSON" in types
        assert "US_SSN" in types

    def test_audit_trail_in_document_order(self) -> None:
        text = "A at B at C."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 1, "redacted_text": "A"},
            {"entity_type": "PERSON", "start": 5, "end": 6, "redacted_text": "B"},
        ]
        result = self.stripper.strip(text, entities)
        starts = [e.start for e in result.entities_stripped]
        assert starts == sorted(starts)

    # ------------------------------------------------------------------
    # Unknown entity type
    # ------------------------------------------------------------------

    def test_unknown_type_uses_redacted(self) -> None:
        text = "Data: XYZ123."
        entities = [
            {"entity_type": "UNKNOWN_TYPE", "start": 6, "end": 12, "redacted_text": "XYZ123"},
        ]
        result = self.stripper.strip(text, entities)
        assert "XYZ123" not in result.text
        assert "[REDACTED]" in result.text

    # ------------------------------------------------------------------
    # Double space cleanup
    # ------------------------------------------------------------------

    def test_cleans_double_spaces(self) -> None:
        """Stripping entities that leave gaps should not produce double spaces."""
        text = "Hello John Smith today."
        entities = [
            {"entity_type": "PERSON", "start": 6, "end": 16, "redacted_text": "John Smith"},
        ]
        result = self.stripper.strip(text, entities)
        assert "  " not in result.text

    # ------------------------------------------------------------------
    # Location / Organization
    # ------------------------------------------------------------------

    def test_strips_location(self) -> None:
        text = "Based in San Francisco."
        entities = [
            {"entity_type": "LOCATION", "start": 9, "end": 22, "redacted_text": "San Francisco"},
        ]
        result = self.stripper.strip(text, entities)
        assert "San Francisco" not in result.text
        assert "a location" in result.text

    def test_strips_organization(self) -> None:
        text = "Works at TechCorp."
        entities = [
            {"entity_type": "ORGANIZATION", "start": 9, "end": 17, "redacted_text": "TechCorp"},
        ]
        result = self.stripper.strip(text, entities)
        assert "TechCorp" not in result.text
        assert "an organization" in result.text
