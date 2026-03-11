"""Tests for Prometheus metrics module."""

from __future__ import annotations

from src.metrics import (
    PROMETHEUS_AVAILABLE,
    record_pii_entities,
    record_pii_action,
    record_cache_hit,
    record_cache_miss,
    record_upstream_request,
    record_upstream_latency,
    record_pipeline_stage,
)


class TestMetricsFunctions:
    """Test that metric recording functions don't crash."""

    def test_record_pii_entities(self) -> None:
        """Recording PII entities should not raise."""
        entities = [
            {"entity_type": "PERSON"},
            {"entity_type": "US_SSN"},
            {"entity_type": "EMAIL_ADDRESS"},
        ]
        record_pii_entities(entities)

    def test_record_pii_action(self) -> None:
        record_pii_action("strip")
        record_pii_action("mask")
        record_pii_action("block")
        record_pii_action("passthrough")

    def test_record_cache_operations(self) -> None:
        record_cache_hit()
        record_cache_miss()

    def test_record_upstream(self) -> None:
        record_upstream_request("openai", "200")
        record_upstream_latency("openai", 0.5)

    def test_record_pipeline_stage(self) -> None:
        record_pipeline_stage("pii_scan", 0.01)
        record_pipeline_stage("classification", 0.005)

    def test_record_with_empty_entities(self) -> None:
        """Empty entity list should not raise."""
        record_pii_entities([])


class TestMetricsEndpoint:
    """Test the /metrics endpoint via the app."""

    def test_prometheus_available(self) -> None:
        """prometheus-client should be installed in dev."""
        assert PROMETHEUS_AVAILABLE
