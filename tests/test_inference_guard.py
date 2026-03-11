"""Tests for CAPE Stage 3 — Inference Attack Detection."""

from __future__ import annotations

import pytest

from src.pipeline.inference_guard import InferenceGuard, InferenceGuardResult


class TestInferenceGuard:
    """Test quasi-identifier detection and inference risk assessment."""

    def setup_method(self) -> None:
        self.guard = InferenceGuard(k_threshold=3)

    # ------------------------------------------------------------------
    # High inference risk
    # ------------------------------------------------------------------

    def test_many_quasi_identifiers_high_risk(self) -> None:
        """Text with many quasi-identifiers should flag high risk."""
        text = (
            "The Chief Technology Officer of AegisGate who graduated from MIT "
            "and received the 2023 Startup Award lives in San Francisco."
        )
        entities = [
            {"entity_type": "PERSON", "start": 4, "end": 30},
        ]
        result = self.guard.analyze(text, entities)

        assert result.overall_level in ("medium", "high")
        assert result.overall_risk > 0.5
        assert len(result.quasi_identifiers_found) >= 2

    def test_job_title_detected_as_quasi_identifier(self) -> None:
        """Job titles should be detected as quasi-identifiers."""
        text = "The CEO was discussing the quarterly results."
        entities = [
            {"entity_type": "PERSON", "start": 4, "end": 7},
        ]
        result = self.guard.analyze(text, entities)
        categories = {q.category for q in result.quasi_identifiers_found}
        assert "job_title" in categories

    def test_education_detected_as_quasi_identifier(self) -> None:
        """Educational institutions should be detected."""
        text = "She graduated from Stanford University with a PhD in Computer Science."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 3},
        ]
        result = self.guard.analyze(text, entities)
        categories = {q.category for q in result.quasi_identifiers_found}
        assert "education" in categories

    # ------------------------------------------------------------------
    # Low inference risk
    # ------------------------------------------------------------------

    def test_generic_text_low_risk(self) -> None:
        """Generic text without quasi-identifiers → low risk."""
        text = "Someone bought groceries and went home to cook dinner."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 7},
        ]
        result = self.guard.analyze(text, entities)
        assert result.overall_level == "low"
        assert result.overall_risk < 0.5

    def test_no_entities_no_risk(self) -> None:
        """No protected entities → no risk."""
        text = "The CEO of TechCorp graduated from Harvard."
        result = self.guard.analyze(text, [])
        assert result.overall_level == "low"
        assert result.overall_risk == 0.0

    # ------------------------------------------------------------------
    # Threshold configuration
    # ------------------------------------------------------------------

    def test_higher_threshold_reduces_risk(self) -> None:
        """Higher k_threshold → lower risk score for same quasi-identifier count."""
        text = "The CEO graduated from MIT."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 7}]

        guard_low = InferenceGuard(k_threshold=2)
        guard_high = InferenceGuard(k_threshold=10)

        result_low = guard_low.analyze(text, entities)
        result_high = guard_high.analyze(text, entities)

        assert result_low.overall_risk >= result_high.overall_risk

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_text(self) -> None:
        """Empty text → no quasi-identifiers."""
        result = self.guard.analyze("", [{"entity_type": "PERSON", "start": 0, "end": 0}])
        assert result.overall_risk == 0.0 or len(result.quasi_identifiers_found) == 0

    def test_no_quasi_identifiers_found(self) -> None:
        """Text with entities but no quasi-identifiers."""
        text = "A person was walking down the street quietly."
        entities = [
            {"entity_type": "PERSON", "start": 2, "end": 8},
        ]
        result = self.guard.analyze(text, entities)
        assert result.overall_level == "low"

    def test_recommendation_string_present(self) -> None:
        """Result always has a non-empty recommendation."""
        text = "The CEO founded a company."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 7}]
        result = self.guard.analyze(text, entities)
        assert len(result.recommendation) > 0

    # ------------------------------------------------------------------
    # Unique events
    # ------------------------------------------------------------------

    def test_unique_event_detected(self) -> None:
        """Award/achievement patterns should be detected."""
        text = "He won the 2023 Nobel Prize in Physics."
        entities = [{"entity_type": "PERSON", "start": 0, "end": 2}]
        result = self.guard.analyze(text, entities)
        categories = {q.category for q in result.quasi_identifiers_found}
        assert "unique_event" in categories

    def test_demographic_patterns(self) -> None:
        """Age and location patterns should be detected."""
        text = "The 45-year-old lives in Brooklyn."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 16}]
        result = self.guard.analyze(text, entities)
        categories = {q.category for q in result.quasi_identifiers_found}
        assert "demographic" in categories
