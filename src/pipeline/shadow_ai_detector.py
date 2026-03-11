"""
Shadow AI usage detector.

Identifies unauthorized or unknown AI provider usage passing through the gateway.
Maintains a registry of known AI domains and detects usage via domain matching,
header analysis, and API path pattern recognition.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from src.models.schemas import ShadowAIDetectionResult

logger = logging.getLogger("aegisgate.shadow_ai")


@dataclass(frozen=True)
class _ProviderInfo:
    provider: str
    category: str


# Built-in registry of known AI provider domains
KNOWN_AI_DOMAINS: dict[str, _ProviderInfo] = {
    # Major LLM providers
    "api.openai.com": _ProviderInfo("OpenAI", "llm"),
    "api.anthropic.com": _ProviderInfo("Anthropic", "llm"),
    "generativelanguage.googleapis.com": _ProviderInfo("Google Gemini", "llm"),
    "api.cohere.ai": _ProviderInfo("Cohere", "llm"),
    "api.mistral.ai": _ProviderInfo("Mistral", "llm"),
    "api.together.xyz": _ProviderInfo("Together AI", "llm"),
    "api.groq.com": _ProviderInfo("Groq", "llm"),
    "api.fireworks.ai": _ProviderInfo("Fireworks AI", "llm"),
    "api.perplexity.ai": _ProviderInfo("Perplexity", "search_llm"),
    "api.deepseek.com": _ProviderInfo("DeepSeek", "llm"),
    # Code AI
    "copilot-proxy.githubusercontent.com": _ProviderInfo("GitHub Copilot", "code_ai"),
    "api.sourcegraph.com": _ProviderInfo("Sourcegraph Cody", "code_ai"),
    "api.cursor.sh": _ProviderInfo("Cursor", "code_ai"),
    "api.tabnine.com": _ProviderInfo("Tabnine", "code_ai"),
    # Web-based AI (chat interfaces)
    "chat.openai.com": _ProviderInfo("ChatGPT Web", "web_ai"),
    "claude.ai": _ProviderInfo("Claude Web", "web_ai"),
    "www.perplexity.ai": _ProviderInfo("Perplexity Web", "web_ai"),
    "gemini.google.com": _ProviderInfo("Gemini Web", "web_ai"),
    # AI-integrated SaaS
    "api.notion.com": _ProviderInfo("Notion AI", "saas_ai"),
    "api.grammarly.com": _ProviderInfo("Grammarly AI", "saas_ai"),
    "api.jasper.ai": _ProviderInfo("Jasper AI", "saas_ai"),
    # Image/Media AI
    "api.stability.ai": _ProviderInfo("Stability AI", "image_ai"),
    "api.midjourney.com": _ProviderInfo("Midjourney", "image_ai"),
    "api.replicate.com": _ProviderInfo("Replicate", "inference"),
}

# AI SDK header signatures
_AI_SDK_HEADERS: dict[str, str] = {
    "openai-python": "OpenAI",
    "openai-node": "OpenAI",
    "anthropic-python": "Anthropic",
    "anthropic-typescript": "Anthropic",
    "anthropic-version": "Anthropic",
    "x-stainless": "OpenAI",
    "cohere-python": "Cohere",
}

# Common AI API path patterns
_AI_PATH_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"/v\d+/chat/completions"),
    re.compile(r"/v\d+/completions"),
    re.compile(r"/v\d+/embeddings"),
    re.compile(r"/v\d+/messages"),
    re.compile(r"/v\d+/images/generations"),
    re.compile(r"/v\d+/audio/transcriptions"),
    re.compile(r"/v\d+/models"),
    re.compile(r"/api/generate"),       # Ollama
    re.compile(r"/api/chat"),           # Ollama
    re.compile(r"/v\d+/engines/.+/completions"),
]


@dataclass
class ApprovedProvider:
    """Configuration for an approved AI provider."""
    provider: str
    allowed_models: list[str]
    approved_by: str = ""
    approved_date: str = ""
    review_date: str = ""


class ShadowAIDetector:
    """
    Detects unauthorized/unknown AI usage passing through the gateway.

    Detection methods:
      1. Domain matching against known AI provider registry
      2. Header analysis for AI SDK signatures
      3. API path pattern matching for AI-like endpoints
    """

    def __init__(
        self,
        approved_domains: list[str] | None = None,
        approved_providers: list[ApprovedProvider] | None = None,
        alert_on_unknown: bool = True,
    ) -> None:
        self._approved_domains: set[str] = set(approved_domains or [])
        self._approved_providers: dict[str, ApprovedProvider] = {}
        if approved_providers:
            for ap in approved_providers:
                self._approved_providers[ap.provider.lower()] = ap
        self._alert_on_unknown = alert_on_unknown

    def detect(
        self,
        target_domain: str,
        request_path: str = "",
        headers: dict[str, str] | None = None,
    ) -> ShadowAIDetectionResult:
        """
        Analyze a request for shadow AI usage.

        Args:
            target_domain: The domain the request is being sent to.
            request_path: The URL path of the request.
            headers: Request headers for SDK signature detection.

        Returns:
            ShadowAIDetectionResult with detection details.
        """
        if not target_domain:
            return ShadowAIDetectionResult(
                is_shadow_ai=False,
                detection_method=None,
                target_domain=None,
                target_provider=None,
                action_taken="allowed",
            )

        domain_lower = target_domain.lower().strip()
        headers = headers or {}

        # 1. Check if domain is in approved list
        if domain_lower in self._approved_domains:
            return ShadowAIDetectionResult(
                is_shadow_ai=False,
                detection_method=None,
                target_domain=domain_lower,
                target_provider=self._identify_provider(domain_lower),
                action_taken="allowed",
            )

        # 2. Check against known AI domains
        known_info = KNOWN_AI_DOMAINS.get(domain_lower)
        if known_info is not None:
            # It's a known AI domain, but is it approved?
            provider_lower = known_info.provider.lower()
            if provider_lower not in self._approved_providers and self._approved_providers:
                logger.warning(
                    "Shadow AI detected: domain=%s provider=%s (not in approved list)",
                    domain_lower, known_info.provider,
                )
                return ShadowAIDetectionResult(
                    is_shadow_ai=True,
                    detection_method="endpoint_match",
                    target_domain=domain_lower,
                    target_provider=known_info.provider,
                    action_taken="logged",
                )
            elif not self._approved_providers:
                # No approved-provider list configured; all known providers pass
                return ShadowAIDetectionResult(
                    is_shadow_ai=False,
                    detection_method=None,
                    target_domain=domain_lower,
                    target_provider=known_info.provider,
                    action_taken="allowed",
                )
            else:
                return ShadowAIDetectionResult(
                    is_shadow_ai=False,
                    detection_method=None,
                    target_domain=domain_lower,
                    target_provider=known_info.provider,
                    action_taken="allowed",
                )

        # 3. Check headers for AI SDK signatures
        header_provider = self._detect_ai_headers(headers)
        if header_provider:
            logger.warning(
                "Shadow AI detected via header analysis: domain=%s provider=%s",
                domain_lower, header_provider,
            )
            return ShadowAIDetectionResult(
                is_shadow_ai=True,
                detection_method="header_analysis",
                target_domain=domain_lower,
                target_provider=header_provider,
                action_taken="logged",
            )

        # 4. Check API path patterns for AI-like endpoints
        if request_path and self._matches_ai_path(request_path):
            logger.warning(
                "Potential shadow AI detected via path pattern: domain=%s path=%s",
                domain_lower, request_path,
            )
            return ShadowAIDetectionResult(
                is_shadow_ai=True,
                detection_method="dns_pattern",
                target_domain=domain_lower,
                target_provider=None,
                action_taken="logged",
            )

        # 5. Unknown domain, not AI-like
        if self._alert_on_unknown:
            # Log but don't flag as shadow AI (might not be AI at all)
            return ShadowAIDetectionResult(
                is_shadow_ai=False,
                detection_method=None,
                target_domain=domain_lower,
                target_provider=None,
                action_taken="allowed",
            )

        return ShadowAIDetectionResult(
            is_shadow_ai=False,
            detection_method=None,
            target_domain=domain_lower,
            target_provider=None,
            action_taken="allowed",
        )

    def detect_from_proxy_request(
        self,
        provider: str,
        model: str | None = None,
    ) -> ShadowAIDetectionResult:
        """
        Check if a proxy request is going to an approved provider/model.
        Used in reverse-proxy mode where we know the provider directly.
        """
        if not self._approved_providers:
            # No approved list configured — everything is allowed
            return ShadowAIDetectionResult(
                is_shadow_ai=False,
                target_provider=provider,
                action_taken="allowed",
            )

        provider_lower = provider.lower()
        approved = self._approved_providers.get(provider_lower)

        if approved is None:
            return ShadowAIDetectionResult(
                is_shadow_ai=True,
                detection_method="unknown_provider",
                target_provider=provider,
                action_taken="logged",
            )

        # Provider is approved — check model if specified
        if model and approved.allowed_models:
            if model not in approved.allowed_models:
                return ShadowAIDetectionResult(
                    is_shadow_ai=True,
                    detection_method="unapproved_model",
                    target_provider=provider,
                    action_taken="logged",
                )

        return ShadowAIDetectionResult(
            is_shadow_ai=False,
            target_provider=provider,
            action_taken="allowed",
        )

    def add_approved_domain(self, domain: str) -> None:
        """Add a domain to the approved list at runtime."""
        self._approved_domains.add(domain.lower().strip())

    def remove_approved_domain(self, domain: str) -> None:
        """Remove a domain from the approved list."""
        self._approved_domains.discard(domain.lower().strip())

    def add_approved_provider(self, provider: ApprovedProvider) -> None:
        """Add or update an approved provider."""
        self._approved_providers[provider.provider.lower()] = provider

    def _identify_provider(self, domain: str) -> str | None:
        """Identify the provider name for a known domain."""
        info = KNOWN_AI_DOMAINS.get(domain)
        return info.provider if info else None

    def _detect_ai_headers(self, headers: dict[str, str]) -> str | None:
        """Check request headers for AI SDK signatures."""
        # Check User-Agent
        user_agent = headers.get("User-Agent", "") + headers.get("user-agent", "")
        for signature, provider in _AI_SDK_HEADERS.items():
            if signature in user_agent.lower():
                return provider

        # Check for Anthropic version header
        if "anthropic-version" in headers or "Anthropic-Version" in headers:
            return "Anthropic"

        # Check for OpenAI-specific headers
        if "OpenAI-Organization" in headers or "openai-organization" in headers:
            return "OpenAI"

        # Check for Azure OpenAI api-version parameter signature
        if "api-version" in headers.get("x-ms-version", ""):
            return "Azure OpenAI"

        return None

    def _matches_ai_path(self, path: str) -> bool:
        """Check if a request path matches common AI API patterns."""
        for pattern in _AI_PATH_PATTERNS:
            if pattern.search(path):
                return True
        return False

    def get_known_domains(self) -> dict[str, dict[str, str]]:
        """Return the full known AI domains registry."""
        return {
            domain: {"provider": info.provider, "category": info.category}
            for domain, info in KNOWN_AI_DOMAINS.items()
        }

    def get_approved_providers(self) -> list[dict[str, Any]]:
        """Return the configured approved providers."""
        return [
            {
                "provider": ap.provider,
                "allowed_models": ap.allowed_models,
                "approved_by": ap.approved_by,
                "approved_date": ap.approved_date,
                "review_date": ap.review_date,
            }
            for ap in self._approved_providers.values()
        ]
