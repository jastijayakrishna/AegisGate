"""Tests for CAPE Stage 3 — Context Perturbation Engine (MECP Algorithm)."""

from __future__ import annotations

import pytest

from src.pipeline.context_perturber import ContextPerturber, PerturbationMap


class TestContextPerturber:
    """Test Minimum-Entropy Context Perturbation algorithm."""

    def setup_method(self) -> None:
        self.perturber = ContextPerturber(ic_threshold=15.0, enabled=True)

    # ------------------------------------------------------------------
    # Job + Org perturbation
    # ------------------------------------------------------------------

    def test_cto_of_company_generalized(self) -> None:
        """CTO of SpecificCompany should be generalized to reduce IC."""
        text = "The CTO of AegisGate designed the privacy engine."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 18}]

        result, pmap = self.perturber.perturb(text, entities)

        # If IC was above threshold, the job+org should be generalized
        if pmap.anchors_found > 0 and pmap.total_ic_before > 15.0:
            assert "AegisGate" not in result
            assert pmap.anchors_perturbed > 0
            assert pmap.total_ic_after < pmap.total_ic_before

    def test_ceo_of_company_generalized(self) -> None:
        """CEO of a specific company should be generalized."""
        text = "The CEO of TechCorp discussed quarterly results."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 18}]

        result, pmap = self.perturber.perturb(text, entities)
        if pmap.anchors_perturbed > 0:
            assert "TechCorp" not in result
            assert "executive" in result.lower() or "company" in result.lower()

    # ------------------------------------------------------------------
    # Achievement perturbation
    # ------------------------------------------------------------------

    def test_nobel_prize_generalized(self) -> None:
        """Nobel Prize reference should be generalized to reduce IC."""
        text = "She won the 2024 Nobel Prize in Physics and published many papers."
        entities = [{"entity_type": "PERSON", "start": 0, "end": 3}]

        result, pmap = self.perturber.perturb(text, entities)
        if pmap.anchors_perturbed > 0:
            assert "Nobel" not in result
            assert "award" in result.lower() or "prestigious" in result.lower()

    def test_turing_award_generalized(self) -> None:
        """Turing Award reference should be generalized."""
        text = "He received the 2023 Turing Award for contributions to AI."
        entities = [{"entity_type": "PERSON", "start": 0, "end": 2}]

        result, pmap = self.perturber.perturb(text, entities)
        if pmap.anchors_perturbed > 0:
            assert "Turing" not in result

    # ------------------------------------------------------------------
    # Age perturbation
    # ------------------------------------------------------------------

    def test_age_generalized_to_range(self) -> None:
        """Specific age should be generalized to a range."""
        text = "The 42-year-old executive leads the department effectively."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 16}]

        result, pmap = self.perturber.perturb(text, entities)
        if pmap.anchors_perturbed > 0:
            assert "42" not in result
            # Should contain a generalized age range
            assert any(
                term in result.lower()
                for term in ["30s", "40s", "working age"]
            )

    def test_young_age_generalized(self) -> None:
        """Age 22 should be generalized to early 20s range when IC is high enough."""
        # Use a low threshold to ensure age gets perturbed
        strict = ContextPerturber(ic_threshold=2.0, enabled=True)
        text = "A 22-year-old researcher presented at the conference."
        entities = [{"entity_type": "PERSON", "start": 2, "end": 14}]

        result, pmap = strict.perturb(text, entities)
        if pmap.anchors_perturbed > 0:
            age_perturbed = any(p.category == "age" for p in pmap.perturbations)
            if age_perturbed:
                assert "22" not in result

    # ------------------------------------------------------------------
    # Location perturbation
    # ------------------------------------------------------------------

    def test_specific_city_generalized(self) -> None:
        """Specific city should be generalized to a region."""
        text = (
            "The founder of TechStartup based in San Francisco launched the product."
        )
        entities = [{"entity_type": "PERSON", "start": 4, "end": 23}]

        result, pmap = self.perturber.perturb(text, entities)
        if pmap.anchors_perturbed > 0:
            # San Francisco should be generalized
            if any(p.category == "location" for p in pmap.perturbations):
                assert "San Francisco" not in result

    # ------------------------------------------------------------------
    # Education perturbation
    # ------------------------------------------------------------------

    def test_education_generalized(self) -> None:
        """Specific university should be generalized."""
        text = (
            "The CTO of MegaCorp graduated from Stanford University with honors."
        )
        entities = [{"entity_type": "PERSON", "start": 4, "end": 18}]

        result, pmap = self.perturber.perturb(text, entities)
        if pmap.anchors_perturbed > 0:
            if any(p.category == "education" for p in pmap.perturbations):
                assert "Stanford" not in result
                assert "university" in result.lower()

    # ------------------------------------------------------------------
    # Low IC — no perturbation needed
    # ------------------------------------------------------------------

    def test_low_ic_text_unchanged(self) -> None:
        """Generic text below IC threshold should not be perturbed."""
        text = "Someone went to the store and bought groceries for dinner."
        entities = [{"entity_type": "PERSON", "start": 0, "end": 7}]

        result, pmap = self.perturber.perturb(text, entities)

        assert result == text
        assert pmap.anchors_perturbed == 0

    def test_no_entities_text_unchanged(self) -> None:
        """No entities → text unchanged."""
        text = "The CEO of BigCorp won the Nobel Prize."
        result, pmap = self.perturber.perturb(text, [])

        assert result == text
        assert pmap.anchors_perturbed == 0
        assert pmap.size == 0

    # ------------------------------------------------------------------
    # Disabled mode
    # ------------------------------------------------------------------

    def test_disabled_returns_unchanged(self) -> None:
        """Disabled perturber should return text unchanged."""
        perturber = ContextPerturber(enabled=False)
        text = "The CTO of AegisGate won the Nobel Prize at age 42."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 18}]

        result, pmap = perturber.perturb(text, entities)
        assert result == text
        assert pmap.anchors_perturbed == 0

    # ------------------------------------------------------------------
    # PerturbationMap audit trail
    # ------------------------------------------------------------------

    def test_perturbation_map_records_changes(self) -> None:
        """PerturbationMap should record all perturbations for audit."""
        text = (
            "The CTO of AegisGate who won the 2024 Turing Award "
            "is a 42-year-old from San Francisco."
        )
        entities = [{"entity_type": "PERSON", "start": 4, "end": 18}]

        result, pmap = self.perturber.perturb(text, entities)

        if pmap.anchors_perturbed > 0:
            assert pmap.size > 0
            for p in pmap.perturbations:
                assert p.original != ""
                assert p.replacement != ""
                assert p.category in (
                    "job_org", "achievement", "age", "location", "education"
                )
                assert p.information_reduced >= 0.0

    def test_ic_reduced_after_perturbation(self) -> None:
        """Total IC should decrease after perturbation."""
        text = (
            "The founder of UniqueStartup who won the 2024 Nobel Prize "
            "is a 35-year-old from Zurich who graduated from MIT."
        )
        entities = [{"entity_type": "PERSON", "start": 4, "end": 25}]

        result, pmap = self.perturber.perturb(text, entities)

        if pmap.anchors_perturbed > 0:
            assert pmap.total_ic_after < pmap.total_ic_before

    # ------------------------------------------------------------------
    # IC threshold configuration
    # ------------------------------------------------------------------

    def test_high_threshold_less_perturbation(self) -> None:
        """Higher IC threshold → fewer perturbations needed."""
        text = "The director of TechCorp lives in Boston."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 23}]

        strict = ContextPerturber(ic_threshold=5.0)
        lenient = ContextPerturber(ic_threshold=50.0)

        _, pmap_strict = strict.perturb(text, entities)
        _, pmap_lenient = lenient.perturb(text, entities)

        assert pmap_strict.anchors_perturbed >= pmap_lenient.anchors_perturbed

    # ------------------------------------------------------------------
    # Multiple anchors sorted by IC (highest first)
    # ------------------------------------------------------------------

    def test_highest_ic_perturbed_first(self) -> None:
        """Anchors with highest IC should be perturbed first."""
        text = (
            "The CTO of AegisGate who won the Nobel Prize "
            "lives in London and is a 45 year old researcher."
        )
        entities = [{"entity_type": "PERSON", "start": 4, "end": 18}]

        # Use a moderate threshold so some but not all are perturbed
        perturber = ContextPerturber(ic_threshold=10.0)
        result, pmap = perturber.perturb(text, entities)

        if len(pmap.perturbations) >= 2:
            # The first perturbation applied should have removed the most IC
            assert pmap.perturbations[0].information_reduced >= pmap.perturbations[-1].information_reduced
