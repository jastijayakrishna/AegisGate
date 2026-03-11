"""
FastAPI dependency injection.

Centralises construction and lifecycle of shared service instances
so they are initialised once and injected wherever needed.
"""

from __future__ import annotations

from functools import lru_cache

from src.config import Settings, get_settings
from src.middleware.rate_limiter import RateLimiter
from src.pipeline.interaction_logger import InteractionLogger
from src.pipeline.policy_engine import PolicyEngine
from src.pipeline.prompt_classifier import PromptClassifier
from src.pipeline.prompt_injection_detector import PromptInjectionDetector
from src.pipeline.shadow_ai_detector import ShadowAIDetector


@lru_cache(maxsize=1)
def get_cached_settings() -> Settings:
    """Return the singleton Settings instance."""
    return get_settings()


@lru_cache(maxsize=1)
def get_rate_limiter() -> RateLimiter:
    settings = get_cached_settings()
    return RateLimiter(
        requests_per_minute=settings.rate_limit_requests_per_minute,
        tokens_per_minute=settings.rate_limit_tokens_per_minute,
        enabled=settings.rate_limit_enabled,
    )


@lru_cache(maxsize=1)
def get_policy_engine() -> PolicyEngine:
    return PolicyEngine()


@lru_cache(maxsize=1)
def get_prompt_classifier() -> PromptClassifier:
    settings = get_cached_settings()
    return PromptClassifier(
        enabled_categories=settings.prompt_classification_categories_list
        if settings.prompt_classification_enabled else [],
    )


@lru_cache(maxsize=1)
def get_injection_detector() -> PromptInjectionDetector:
    settings = get_cached_settings()
    return PromptInjectionDetector(sensitivity=settings.prompt_injection_sensitivity)


@lru_cache(maxsize=1)
def get_shadow_ai_detector() -> ShadowAIDetector:
    settings = get_cached_settings()
    return ShadowAIDetector(
        approved_domains=settings.shadow_ai_known_domains_list,
        alert_on_unknown=settings.shadow_ai_alert_on_unknown,
    )


@lru_cache(maxsize=1)
def get_interaction_logger() -> InteractionLogger:
    return InteractionLogger()


# PII Scanner is initialised lazily in main.py lifespan because
# Presidio engine loading is expensive and must happen once.
_pii_scanner = None


def set_pii_scanner(scanner: object) -> None:
    """Store the initialised PII scanner for DI."""
    global _pii_scanner
    _pii_scanner = scanner


def get_pii_scanner():  # type: ignore[no-untyped-def]
    """Return the initialised PII scanner."""
    if _pii_scanner is None:
        raise RuntimeError("PII scanner not initialised. Check application startup.")
    return _pii_scanner
