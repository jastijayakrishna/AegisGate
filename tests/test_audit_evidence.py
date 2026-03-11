"""Tests for the audit evidence_generator module."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.audit.evidence_generator import _compute_compliance_score, export_to_csv
from src.models.schemas import ComplianceEvidenceExport


# -----------------------------------------------------------------------
# _compute_compliance_score
# -----------------------------------------------------------------------

class TestComputeComplianceScore:
    def test_zero_interactions_returns_100(self) -> None:
        score = _compute_compliance_score(
            total=0,
            pii_count=0,
            injection_count=0,
            shadow_count=0,
            blocked_count=0,
        )
        assert score == 100.0

    def test_pii_detections_reduce_score(self) -> None:
        score = _compute_compliance_score(
            total=100,
            pii_count=10,
            injection_count=0,
            shadow_count=0,
            blocked_count=0,
        )
        assert score < 100.0

    def test_all_clean_returns_100(self) -> None:
        score = _compute_compliance_score(
            total=100,
            pii_count=0,
            injection_count=0,
            shadow_count=0,
            blocked_count=0,
        )
        assert score == 100.0

    def test_high_pii_rate_large_penalty(self) -> None:
        score = _compute_compliance_score(
            total=10,
            pii_count=10,
            injection_count=0,
            shadow_count=0,
            blocked_count=0,
        )
        assert score < 100.0
        # Penalty is min(20, pii_rate * 100) = min(20, 100) = 20
        assert score <= 80.0

    def test_enforcement_bonus(self) -> None:
        """Blocking detected issues should give a bonus."""
        score_without = _compute_compliance_score(
            total=100,
            pii_count=10,
            injection_count=5,
            shadow_count=0,
            blocked_count=0,
        )
        score_with = _compute_compliance_score(
            total=100,
            pii_count=10,
            injection_count=5,
            shadow_count=0,
            blocked_count=10,
        )
        assert score_with > score_without

    def test_score_never_below_zero(self) -> None:
        score = _compute_compliance_score(
            total=1,
            pii_count=1,
            injection_count=1,
            shadow_count=1,
            blocked_count=0,
        )
        assert score >= 0.0

    def test_score_never_above_100(self) -> None:
        score = _compute_compliance_score(
            total=1,
            pii_count=0,
            injection_count=0,
            shadow_count=0,
            blocked_count=1,
        )
        assert score <= 100.0


# -----------------------------------------------------------------------
# export_to_csv
# -----------------------------------------------------------------------

class TestExportToCSV:
    def test_empty_data_returns_empty_string(self) -> None:
        evidence = ComplianceEvidenceExport(
            export_format="csv",
            generated_at=datetime.now(UTC),
            period_start=datetime(2024, 1, 1, tzinfo=UTC),
            period_end=datetime(2024, 12, 31, tzinfo=UTC),
            total_interactions=0,
            summary={},
            data=[],
        )
        result = export_to_csv(evidence)
        assert result == ""

    def test_non_empty_data_produces_csv(self) -> None:
        evidence = ComplianceEvidenceExport(
            export_format="csv",
            generated_at=datetime.now(UTC),
            period_start=datetime(2024, 1, 1, tzinfo=UTC),
            period_end=datetime(2024, 12, 31, tzinfo=UTC),
            total_interactions=1,
            summary={},
            data=[
                {
                    "id": "int-001",
                    "provider": "openai",
                    "model": "gpt-4o",
                    "pii_detected": False,
                    "injection_detected": False,
                }
            ],
        )
        result = export_to_csv(evidence)
        assert "id" in result
        assert "int-001" in result
        assert "openai" in result
