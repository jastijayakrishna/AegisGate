"""Tests for the PII scanner schemas and edge cases.

NOTE: These tests do NOT instantiate the actual PIIScanner class (which
requires spaCy and Presidio models to be installed). Instead they test:
  - The PIIScanResult schema directly
  - Schema validation
  - Edge-case inputs at the schema level
"""

from __future__ import annotations

import pytest

from src.models.schemas import PIIEntity, PIIScanResult


# -----------------------------------------------------------------------
# PIIScanResult schema construction
# -----------------------------------------------------------------------

class TestPIIScanResultSchema:
    def test_create_result_with_entities(self) -> None:
        entity = PIIEntity(
            entity_type="CREDIT_CARD",
            start=10,
            end=26,
            score=0.95,
            redacted_text="4111111111111111",
        )
        result = PIIScanResult(
            has_pii=True,
            entities=[entity],
            action_taken="redacted",
            redacted_text="Card: [CREDIT_CARD_1]",
            entity_counts={"CREDIT_CARD": 1},
        )
        assert result.has_pii is True
        assert len(result.entities) == 1
        assert result.entities[0].entity_type == "CREDIT_CARD"
        assert result.entities[0].score == 0.95
        assert result.action_taken == "redacted"
        assert result.entity_counts["CREDIT_CARD"] == 1

    def test_create_empty_result(self) -> None:
        result = PIIScanResult(
            has_pii=False,
            entities=[],
            entity_counts={},
        )
        assert result.has_pii is False
        assert len(result.entities) == 0
        assert result.action_taken is None
        assert result.redacted_text is None

    def test_multiple_entity_types(self) -> None:
        entities = [
            PIIEntity(entity_type="PERSON", start=0, end=8, score=0.85),
            PIIEntity(entity_type="EMAIL_ADDRESS", start=20, end=40, score=0.92),
            PIIEntity(entity_type="PHONE_NUMBER", start=50, end=62, score=0.88),
        ]
        result = PIIScanResult(
            has_pii=True,
            entities=entities,
            action_taken="logged",
            entity_counts={"PERSON": 1, "EMAIL_ADDRESS": 1, "PHONE_NUMBER": 1},
        )
        assert result.has_pii is True
        assert len(result.entities) == 3
        types = {e.entity_type for e in result.entities}
        assert types == {"PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"}


# -----------------------------------------------------------------------
# Empty input edge case
# -----------------------------------------------------------------------

class TestEmptyInputEdgeCase:
    def test_empty_input_returns_no_pii(self) -> None:
        """An empty-input scenario should be represented with has_pii=False."""
        result = PIIScanResult(
            has_pii=False,
            entities=[],
            action_taken="logged",
            redacted_text="",
            entity_counts={},
        )
        assert result.has_pii is False
        assert result.entities == []
        assert result.entity_counts == {}


# -----------------------------------------------------------------------
# PIIEntity schema
# -----------------------------------------------------------------------

class TestPIIEntitySchema:
    def test_entity_fields(self) -> None:
        entity = PIIEntity(
            entity_type="US_SSN",
            start=5,
            end=16,
            score=0.9,
            redacted_text="123-45-6789",
        )
        assert entity.entity_type == "US_SSN"
        assert entity.start == 5
        assert entity.end == 16
        assert entity.score == 0.9
        assert entity.redacted_text == "123-45-6789"

    def test_entity_optional_redacted_text(self) -> None:
        entity = PIIEntity(
            entity_type="PERSON",
            start=0,
            end=10,
            score=0.8,
        )
        assert entity.redacted_text is None

    def test_entity_serialization(self) -> None:
        entity = PIIEntity(
            entity_type="CREDIT_CARD",
            start=0,
            end=16,
            score=0.95,
            redacted_text="4111111111111111",
        )
        data = entity.model_dump()
        assert data["entity_type"] == "CREDIT_CARD"
        assert data["start"] == 0
        assert data["end"] == 16
        assert data["score"] == 0.95

    def test_scan_result_serialization(self) -> None:
        result = PIIScanResult(
            has_pii=True,
            entities=[
                PIIEntity(entity_type="PERSON", start=0, end=5, score=0.85),
            ],
            action_taken="logged",
            entity_counts={"PERSON": 1},
        )
        data = result.model_dump()
        assert data["has_pii"] is True
        assert len(data["entities"]) == 1
        assert data["entity_counts"] == {"PERSON": 1}
