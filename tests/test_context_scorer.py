"""Tests for CAPE Stage 1 — Context Risk Scoring."""

from __future__ import annotations

import pytest

from src.pipeline.context_scorer import ContextScorer, ContextScoreResult


class TestContextScorer:
    """Test context-aware PII risk scoring."""

    def setup_method(self) -> None:
        self.scorer = ContextScorer()

    # ------------------------------------------------------------------
    # Medical context
    # ------------------------------------------------------------------

    def test_person_in_medical_context_high_risk(self) -> None:
        """A person name in medical context should get high risk."""
        text = "Patient John Smith was diagnosed with diabetes at the hospital clinic."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.9, "redacted_text": "John Smith"},
        ]
        result = self.scorer.score(text, entities)

        assert result.dominant_domain == "medical"
        assert result.entities[0].context_risk >= 0.8
        assert result.entities[0].domain == "medical"

    def test_person_in_public_context_low_risk(self) -> None:
        """A person name in public/press context should get low risk."""
        text = "CEO John Smith announced the press release at the conference."
        entities = [
            {"entity_type": "PERSON", "start": 4, "end": 14, "score": 0.9, "redacted_text": "John Smith"},
        ]
        result = self.scorer.score(text, entities)

        assert result.entities[0].context_risk <= 0.4
        assert result.entities[0].domain == "public"

    # ------------------------------------------------------------------
    # Always-critical types
    # ------------------------------------------------------------------

    def test_ssn_always_critical_regardless_of_context(self) -> None:
        """SSN should always be risk=1.0, even in public context."""
        text = "The CEO shared SSN 123-45-6789 during the press conference."
        entities = [
            {"entity_type": "US_SSN", "start": 19, "end": 30, "score": 0.95, "redacted_text": "123-45-6789"},
        ]
        result = self.scorer.score(text, entities)
        assert result.entities[0].context_risk == 1.0

    def test_credit_card_always_critical(self) -> None:
        """Credit card should always be risk=1.0."""
        text = "Card number 4111-1111-1111-1111 was used in the published article."
        entities = [
            {"entity_type": "CREDIT_CARD", "start": 12, "end": 31, "score": 0.95, "redacted_text": "4111-1111-1111-1111"},
        ]
        result = self.scorer.score(text, entities)
        assert result.entities[0].context_risk == 1.0

    # ------------------------------------------------------------------
    # Co-occurrence
    # ------------------------------------------------------------------

    def test_co_occurrence_boosts_risk(self) -> None:
        """Name + SSN together should boost risk for both."""
        text = "John Smith SSN 123-45-6789 was seen at the clinic."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "score": 0.9, "redacted_text": "John Smith"},
            {"entity_type": "US_SSN", "start": 15, "end": 26, "score": 0.95, "redacted_text": "123-45-6789"},
        ]
        result = self.scorer.score(text, entities)

        assert result.co_occurrence_triggered is True
        person_entity = next(e for e in result.entities if e.entity_type == "PERSON")
        assert person_entity.co_occurrence_boost > 0

    # ------------------------------------------------------------------
    # Financial context
    # ------------------------------------------------------------------

    def test_person_in_financial_context_medium_high_risk(self) -> None:
        """Person in financial context should get elevated risk."""
        text = "John Smith's account balance shows transaction history and loan payment."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "score": 0.9, "redacted_text": "John Smith"},
        ]
        result = self.scorer.score(text, entities)
        assert result.dominant_domain == "financial"
        assert result.entities[0].context_risk >= 0.7

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_entities(self) -> None:
        """Empty entities should return clean result."""
        result = self.scorer.score("Some text", [])
        assert result.entities == []
        assert result.dominant_domain == "generic"
        assert result.max_context_risk == 0.0

    def test_generic_context_default_risk(self) -> None:
        """Text with no domain keywords should use default risk values."""
        text = "Hello there, it's a nice day for walking."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 5, "score": 0.5, "redacted_text": "Hello"},
        ]
        result = self.scorer.score(text, entities)
        assert result.dominant_domain == "generic"

    def test_multiple_entities_multiple_domains(self) -> None:
        """Multiple entities scored independently."""
        text = "Patient John Smith emailed to doctor@hospital.com about treatment."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.9, "redacted_text": "John Smith"},
            {"entity_type": "EMAIL_ADDRESS", "start": 29, "end": 48, "score": 0.9, "redacted_text": "doctor@hospital.com"},
        ]
        result = self.scorer.score(text, entities)
        assert len(result.entities) == 2
        assert result.max_context_risk > 0

    def test_domain_scores_returned(self) -> None:
        """Domain scores dict should have detected domains."""
        text = "The patient needs medication and treatment at the hospital."
        entities = [
            {"entity_type": "PERSON", "start": 4, "end": 11, "score": 0.5, "redacted_text": "patient"},
        ]
        result = self.scorer.score(text, entities)
        assert "medical" in result.domain_scores
