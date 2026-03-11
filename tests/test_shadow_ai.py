"""Tests for the ShadowAIDetector pipeline component."""

from __future__ import annotations

import pytest

from src.pipeline.shadow_ai_detector import ApprovedProvider, ShadowAIDetector


@pytest.fixture
def detector_no_approved() -> ShadowAIDetector:
    """Detector with no approved providers configured."""
    return ShadowAIDetector()


@pytest.fixture
def detector_with_approved() -> ShadowAIDetector:
    """Detector with OpenAI as the only approved provider."""
    return ShadowAIDetector(
        approved_domains=["api.openai.com"],
        approved_providers=[
            ApprovedProvider(
                provider="OpenAI",
                allowed_models=["gpt-4o", "gpt-4o-mini"],
            )
        ],
    )


# -----------------------------------------------------------------------
# Known domain with no approved providers
# -----------------------------------------------------------------------

class TestKnownDomainNoApprovedList:
    def test_known_domain_passes_when_no_approved_list(
        self, detector_no_approved: ShadowAIDetector
    ) -> None:
        """When no approved providers are configured, known AI domains pass."""
        result = detector_no_approved.detect("api.openai.com")
        assert result.is_shadow_ai is False
        assert result.target_provider == "OpenAI"
        assert result.action_taken == "allowed"


# -----------------------------------------------------------------------
# Known AI domain not in approved list
# -----------------------------------------------------------------------

class TestKnownDomainNotApproved:
    def test_known_unapproved_domain_flagged(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        """A known AI domain not in the approved list should be flagged as shadow AI."""
        result = detector_with_approved.detect("api.anthropic.com")
        assert result.is_shadow_ai is True
        assert result.detection_method == "endpoint_match"
        assert result.target_provider == "Anthropic"
        assert result.action_taken == "logged"


# -----------------------------------------------------------------------
# Approved domain passes
# -----------------------------------------------------------------------

class TestApprovedDomainPasses:
    def test_approved_domain_passes(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect("api.openai.com")
        assert result.is_shadow_ai is False
        assert result.action_taken == "allowed"


# -----------------------------------------------------------------------
# Unknown domain passes if not AI-like
# -----------------------------------------------------------------------

class TestUnknownDomainPasses:
    def test_unknown_non_ai_domain_passes(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect("www.example.com")
        assert result.is_shadow_ai is False
        assert result.action_taken == "allowed"


# -----------------------------------------------------------------------
# Header detection
# -----------------------------------------------------------------------

class TestHeaderDetection:
    def test_openai_sdk_header_detected(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect(
            "custom-proxy.example.com",
            headers={"User-Agent": "openai-python/1.0.0"},
        )
        assert result.is_shadow_ai is True
        assert result.detection_method == "header_analysis"
        assert result.target_provider == "OpenAI"

    def test_anthropic_version_header_detected(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect(
            "custom-proxy.example.com",
            headers={"anthropic-version": "2023-06-01"},
        )
        assert result.is_shadow_ai is True
        assert result.detection_method == "header_analysis"
        assert result.target_provider == "Anthropic"


# -----------------------------------------------------------------------
# AI path pattern detection
# -----------------------------------------------------------------------

class TestAIPathPatternDetection:
    def test_chat_completions_path_detected(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect(
            "unknown-ai.example.com",
            request_path="/v1/chat/completions",
        )
        assert result.is_shadow_ai is True
        assert result.detection_method == "dns_pattern"

    def test_embeddings_path_detected(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect(
            "unknown-ai.example.com",
            request_path="/v1/embeddings",
        )
        assert result.is_shadow_ai is True


# -----------------------------------------------------------------------
# detect_from_proxy_request
# -----------------------------------------------------------------------

class TestDetectFromProxyRequest:
    def test_approved_provider_passes(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect_from_proxy_request(
            provider="OpenAI", model="gpt-4o"
        )
        assert result.is_shadow_ai is False
        assert result.action_taken == "allowed"

    def test_unapproved_provider_flagged(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect_from_proxy_request(
            provider="Anthropic", model="claude-3-opus"
        )
        assert result.is_shadow_ai is True
        assert result.detection_method == "unknown_provider"

    def test_no_approved_list_allows_all(
        self, detector_no_approved: ShadowAIDetector
    ) -> None:
        result = detector_no_approved.detect_from_proxy_request(
            provider="SomeRandomProvider"
        )
        assert result.is_shadow_ai is False

    def test_unapproved_model_flagged(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect_from_proxy_request(
            provider="OpenAI", model="gpt-3.5-turbo"
        )
        assert result.is_shadow_ai is True
        assert result.detection_method == "unapproved_model"


# -----------------------------------------------------------------------
# Empty domain
# -----------------------------------------------------------------------

class TestEmptyDomain:
    def test_empty_domain_returns_not_shadow(
        self, detector_with_approved: ShadowAIDetector
    ) -> None:
        result = detector_with_approved.detect("")
        assert result.is_shadow_ai is False
        assert result.target_domain is None
