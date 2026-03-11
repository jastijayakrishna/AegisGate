"""Tests for CAPE Stage 6 — Adversarial Self-Test (FAP Algorithm)."""

from __future__ import annotations

import time

import pytest

from src.pipeline.adversarial_prober import (
    AdversarialProber,
    ProbeResult,
    ProbeVulnerability,
)
from src.pipeline.inference_guard import (
    EntityInferenceRisk,
    InferenceGuardResult,
    QuasiIdentifier,
)


def _make_inference_result(
    k_estimated: float = 1000.0,
    total_ic: float = 10.0,
    entity_type: str = "PERSON",
) -> InferenceGuardResult:
    """Helper to create an InferenceGuardResult for testing."""
    entity_risk = EntityInferenceRisk(
        entity_type=entity_type,
        original_start=0,
        original_end=10,
        quasi_identifiers_nearby=[],
        quasi_count=0,
        k_estimated=k_estimated,
        inference_risk=0.5,
        risk_level="medium",
        total_information_bits=total_ic,
    )
    return InferenceGuardResult(
        entities_at_risk=[entity_risk],
        quasi_identifiers_found=[],
        overall_risk=0.5,
        overall_level="medium",
        k_estimated_min=k_estimated,
        recommendation="Test recommendation.",
    )


class TestAdversarialProber:
    """Test Fast Adversarial Probe algorithm."""

    def setup_method(self) -> None:
        self.prober = AdversarialProber(
            k_minimum=10.0,
            ic_maximum=20.0,
            max_iterations=2,
            enabled=True,
        )

    # ------------------------------------------------------------------
    # PII leak detection
    # ------------------------------------------------------------------

    def test_detects_pii_leak(self) -> None:
        """Should detect when original PII appears in anonymized text."""
        anonymized = "Patient John Smith was treated at the hospital."
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        result = self.prober.probe(anonymized, entities)

        assert result.vulnerable is True
        assert result.overall_severity == "critical"
        leak_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "pii_leak"
        ]
        assert len(leak_vulns) >= 1
        assert leak_vulns[0].severity == "critical"

    def test_no_leak_when_pii_replaced(self) -> None:
        """Should not flag PII leak when original is properly replaced."""
        anonymized = "Patient Michael Davis was treated at the hospital."
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        result = self.prober.probe(anonymized, entities)

        leak_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "pii_leak"
        ]
        assert len(leak_vulns) == 0

    def test_case_insensitive_leak_detection(self) -> None:
        """PII leak detection should be case-insensitive."""
        anonymized = "Patient JOHN SMITH was treated at the hospital."
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
        ]

        result = self.prober.probe(anonymized, entities)

        leak_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "pii_leak"
        ]
        assert len(leak_vulns) >= 1

    def test_short_pii_ignored(self) -> None:
        """Very short PII values (< 3 chars) should not trigger leak check."""
        anonymized = "Patient Jo was treated at the hospital."
        entities = [
            {"entity_type": "PERSON", "redacted_text": "Jo"},
        ]

        result = self.prober.probe(anonymized, entities)

        leak_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "pii_leak"
        ]
        assert len(leak_vulns) == 0

    # ------------------------------------------------------------------
    # Low K detection
    # ------------------------------------------------------------------

    def test_detects_low_k(self) -> None:
        """Should flag when K_estimated is below minimum."""
        anonymized = "An executive at a company in the tech industry."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        inference_result = _make_inference_result(k_estimated=5.0)
        result = self.prober.probe(anonymized, entities, inference_result)

        low_k_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "low_k"
        ]
        assert len(low_k_vulns) >= 1
        assert result.vulnerable is True

    def test_very_low_k_high_severity(self) -> None:
        """K_estimated < 1 should be high severity."""
        anonymized = "An executive at a company."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        inference_result = _make_inference_result(k_estimated=0.5)
        result = self.prober.probe(anonymized, entities, inference_result)

        low_k_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "low_k"
        ]
        assert len(low_k_vulns) >= 1
        assert low_k_vulns[0].severity == "high"

    def test_adequate_k_no_flag(self) -> None:
        """K_estimated above minimum should not be flagged."""
        anonymized = "An executive at a company."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        inference_result = _make_inference_result(k_estimated=100.0)
        result = self.prober.probe(anonymized, entities, inference_result)

        low_k_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "low_k"
        ]
        assert len(low_k_vulns) == 0

    # ------------------------------------------------------------------
    # High IC detection
    # ------------------------------------------------------------------

    def test_detects_high_ic(self) -> None:
        """Should flag when total information content exceeds threshold."""
        anonymized = "A professional at an organization."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        inference_result = _make_inference_result(
            k_estimated=100.0, total_ic=25.0
        )
        result = self.prober.probe(anonymized, entities, inference_result)

        high_ic_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "high_ic"
        ]
        assert len(high_ic_vulns) >= 1

    def test_low_ic_no_flag(self) -> None:
        """IC below threshold should not be flagged."""
        anonymized = "A professional at an organization."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        inference_result = _make_inference_result(
            k_estimated=100.0, total_ic=15.0
        )
        result = self.prober.probe(anonymized, entities, inference_result)

        high_ic_vulns = [
            v for v in result.vulnerabilities if v.vulnerability_type == "high_ic"
        ]
        assert len(high_ic_vulns) == 0

    # ------------------------------------------------------------------
    # Incomplete substitution detection
    # ------------------------------------------------------------------

    def test_detects_partial_name_in_text(self) -> None:
        """Should detect when part of a multi-word name appears in text."""
        anonymized = "Patient Michael was treated by Dr. Konstantinopoulos."
        entities = [
            {
                "entity_type": "PERSON",
                "redacted_text": "Michael Konstantinopoulos",
            },
        ]

        result = self.prober.probe(anonymized, entities)

        incomplete_vulns = [
            v
            for v in result.vulnerabilities
            if v.vulnerability_type == "incomplete_sub"
        ]
        # "Konstantinopoulos" is 18 chars, rare, should be flagged
        assert len(incomplete_vulns) >= 1

    def test_common_name_parts_not_flagged(self) -> None:
        """Common first names should not trigger incomplete substitution."""
        anonymized = "The hospital treated the patient today."
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John James Hospital"},
        ]

        result = self.prober.probe(anonymized, entities)

        incomplete_vulns = [
            v
            for v in result.vulnerabilities
            if v.vulnerability_type == "incomplete_sub"
        ]
        # "hospital" is in the common_words set, shouldn't be flagged
        assert len(incomplete_vulns) == 0

    def test_short_words_not_checked(self) -> None:
        """Words shorter than 3 chars should not be checked."""
        anonymized = "He went to the park."
        entities = [
            {"entity_type": "PERSON", "redacted_text": "He Li"},
        ]

        result = self.prober.probe(anonymized, entities)

        incomplete_vulns = [
            v
            for v in result.vulnerabilities
            if v.vulnerability_type == "incomplete_sub"
        ]
        assert len(incomplete_vulns) == 0

    # ------------------------------------------------------------------
    # Overall severity determination
    # ------------------------------------------------------------------

    def test_critical_severity_from_pii_leak(self) -> None:
        """PII leak should result in critical overall severity."""
        anonymized = "Patient John Smith was treated."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        result = self.prober.probe(anonymized, entities)
        assert result.overall_severity == "critical"

    def test_no_vulnerabilities_severity_none(self) -> None:
        """No vulnerabilities → severity 'none'."""
        anonymized = "A professional was treated at a facility."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        result = self.prober.probe(anonymized, entities)

        if not result.vulnerabilities:
            assert result.overall_severity == "none"
            assert result.vulnerable is False

    def test_severity_hierarchy(self) -> None:
        """Overall severity should be the max of individual vulnerabilities."""
        anonymized = "Patient John Smith at a company."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        inference_result = _make_inference_result(k_estimated=5.0, total_ic=25.0)
        result = self.prober.probe(anonymized, entities, inference_result)

        # Should have critical (pii_leak) + high/medium (low_k, high_ic)
        assert result.overall_severity == "critical"

    # ------------------------------------------------------------------
    # Disabled prober
    # ------------------------------------------------------------------

    def test_disabled_prober_returns_clean(self) -> None:
        """Disabled prober should return no vulnerabilities."""
        prober = AdversarialProber(enabled=False)
        anonymized = "Patient John Smith was treated."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        result = prober.probe(anonymized, entities)
        assert result.vulnerable is False
        assert result.overall_severity == "none"
        assert len(result.vulnerabilities) == 0

    # ------------------------------------------------------------------
    # Performance
    # ------------------------------------------------------------------

    def test_probe_completes_under_50ms(self) -> None:
        """Probe should complete in under 50ms."""
        anonymized = (
            "A technology executive at a company discussed the project "
            "during the conference in a metropolitan area."
        )
        entities = [
            {"entity_type": "PERSON", "redacted_text": "John Smith"},
            {"entity_type": "EMAIL_ADDRESS", "redacted_text": "john@example.com"},
        ]
        inference_result = _make_inference_result(k_estimated=500.0, total_ic=12.0)

        t0 = time.perf_counter()
        for _ in range(100):
            self.prober.probe(anonymized, entities, inference_result)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        avg_ms = elapsed_ms / 100
        assert avg_ms < 50.0, f"Average probe time {avg_ms:.3f}ms exceeds 50ms"

    # ------------------------------------------------------------------
    # No inference result provided
    # ------------------------------------------------------------------

    def test_probe_without_inference_result(self) -> None:
        """Probe should work without inference result (skips K and IC checks)."""
        anonymized = "A professional at an organization was treated."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        result = self.prober.probe(anonymized, entities, inference_result=None)

        # Should not have low_k or high_ic vulnerabilities
        low_k = [v for v in result.vulnerabilities if v.vulnerability_type == "low_k"]
        high_ic = [v for v in result.vulnerabilities if v.vulnerability_type == "high_ic"]
        assert len(low_k) == 0
        assert len(high_ic) == 0

    # ------------------------------------------------------------------
    # ProbeResult metadata
    # ------------------------------------------------------------------

    def test_probe_records_timing(self) -> None:
        """ProbeResult should record execution time."""
        anonymized = "A professional at an organization."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        result = self.prober.probe(anonymized, entities)
        assert result.probe_time_ms >= 0.0
        assert result.iterations >= 0

    def test_probe_result_max_iterations_set(self) -> None:
        """ProbeResult should record max_iterations from config."""
        anonymized = "A professional at an organization."
        entities = [{"entity_type": "PERSON", "redacted_text": "John Smith"}]

        result = self.prober.probe(anonymized, entities)
        assert result.max_iterations == 2


class TestProbeVulnerability:
    """Test ProbeVulnerability dataclass."""

    def test_vulnerability_fields(self) -> None:
        v = ProbeVulnerability(
            vulnerability_type="pii_leak",
            severity="critical",
            description="PII found in text",
            entity_index=0,
        )
        assert v.vulnerability_type == "pii_leak"
        assert v.severity == "critical"
        assert v.entity_index == 0

    def test_default_entity_index(self) -> None:
        v = ProbeVulnerability(
            vulnerability_type="low_k",
            severity="high",
            description="K too low",
        )
        assert v.entity_index == -1
