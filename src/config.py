"""
AegisGate configuration module.

All settings are loaded from environment variables and/or a .env file.
Every setting has a sensible default so the system runs with zero configuration.
"""

from __future__ import annotations

import logging
import secrets
import sys
from pathlib import Path
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("aegisgate.config")


class Settings(BaseSettings):
    """Central configuration for AegisGate. Loaded once at startup."""

    model_config = SettingsConfigDict(
        env_prefix="AEGISGATE_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Server ---
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 4
    log_level: str = "INFO"
    cors_origins: str = ""  # comma-separated origins, empty = allow all (dev only)
    max_request_body_bytes: int = 10_485_760  # 10 MB
    graceful_shutdown_timeout: int = 30  # seconds
    json_logging: bool = False  # set True for production (JSON log format)

    # --- Database ---
    database_url: str = "sqlite+aiosqlite:///./aegisgate.db"

    # --- Authentication ---
    admin_api_key: str = ""
    require_auth: bool = True

    # --- Provider API Keys ---
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # --- PII Scanner ---
    pii_enabled: bool = True
    pii_score_threshold: float = 0.7
    pii_default_action: Literal["redact", "block", "log_only"] = "redact"
    pii_entities: str = (
        "PERSON,EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,US_SSN,"
        "IBAN_CODE,IP_ADDRESS,CRYPTO,US_BANK_NUMBER,US_PASSPORT,"
        "UK_NHS,US_DRIVER_LICENSE,US_ITIN"
    )

    # --- Tokenization ---
    tokenization_enabled: bool = True

    # --- Prompt Classification ---
    prompt_classification_enabled: bool = True
    prompt_classification_categories: str = (
        "source_code,financial_data,customer_data,medical_data,"
        "credentials,internal_documents,legal_data,hr_data,general"
    )

    # --- Prompt Injection Detection ---
    prompt_injection_enabled: bool = True
    prompt_injection_action: Literal["block", "warn", "log_only"] = "block"
    prompt_injection_sensitivity: Literal["low", "medium", "high"] = "medium"

    # --- Shadow AI Discovery ---
    shadow_ai_enabled: bool = True
    shadow_ai_known_domains: str = (
        "api.openai.com,api.anthropic.com,api.cohere.ai,"
        "api.mistral.ai,generativelanguage.googleapis.com"
    )
    shadow_ai_alert_on_unknown: bool = True

    # --- AI Inventory ---
    inventory_enabled: bool = True
    inventory_auto_register: bool = True

    # --- Policy Engine ---
    policies_enabled: bool = True
    max_prompt_tokens: int = 100_000
    blocked_models: str = ""
    allowed_models: str = ""
    default_model_policy: Literal["allowlist", "blocklist"] = "allowlist"

    # --- Rate Limiting ---
    rate_limit_enabled: bool = True
    rate_limit_requests_per_minute: int = 60
    rate_limit_tokens_per_minute: int = 100_000

    # --- Upstream ---
    upstream_timeout: float = 120.0  # seconds
    upstream_max_retries: int = 2
    upstream_retry_backoff: float = 1.0  # base seconds for exponential backoff

    # --- Pipeline ---
    pipeline_stage_timeout: float = 30.0  # seconds per pipeline stage

    # --- CAPE (Context-Aware Privacy Engine) ---
    cape_enabled: bool = True
    cape_context_risk_threshold: float = 0.4  # entities below this risk → not protected
    cape_semantic_mode: bool = True  # True = realistic fakes, False = dead tokens
    cape_inference_k_threshold: int = 3  # quasi-identifier count triggering warning
    cape_inference_action: Literal["warn", "generalize", "block"] = "warn"

    # --- CAPE v2: Context Perturbation (Stage 3) ---
    cape_perturbation_enabled: bool = True
    cape_perturbation_ic_threshold: float = 15.0  # max info content bits before perturbation

    # --- CAPE v2: Information Budget Tracker (Stage 4) ---
    cape_info_budget_enabled: bool = True
    cape_info_budget_bits: float = 5.0  # max bits per entity across turns
    cape_info_budget_ttl_hours: int = 24  # budget reset period

    # --- CAPE v2: Adversarial Self-Test (Stage 6) ---
    cape_adversarial_probe_enabled: bool = True
    cape_adversarial_max_iterations: int = 2  # max probe-fix cycles
    cape_adversarial_k_minimum: float = 10.0  # min acceptable K_estimated
    cape_adversarial_ic_maximum: float = 20.0  # max acceptable IC bits

    # --- Demo Mode ---
    demo_enabled: bool = True
    demo_forward_to_llm: bool = False  # Only forward to LLM if True + API key set

    # --- Audit ---
    audit_retention_days: int = 365
    audit_export_format: Literal["json", "csv"] = "json"

    # --- Lineage Tracking ---
    lineage_enabled: bool = True

    # --- Policy Simulation ---
    simulation_batch_size: int = 500

    # ---- Parsed helpers (computed, not from env) ----

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}, got '{v}'")
        return upper

    @field_validator("pii_score_threshold")
    @classmethod
    def _validate_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("pii_score_threshold must be between 0.0 and 1.0")
        return v

    @model_validator(mode="after")
    def _auto_generate_admin_key(self) -> "Settings":
        if not self.admin_api_key:
            self.admin_api_key = f"ag_admin_{secrets.token_urlsafe(32)}"
            print(
                "\n"
                "=" * 70 + "\n"
                "  WARNING: No AEGISGATE_ADMIN_API_KEY configured.\n"
                f"  Auto-generated admin key: {self.admin_api_key}\n"
                "  Save this key — it will NOT be shown again unless you restart.\n"
                "  Set AEGISGATE_ADMIN_API_KEY in your .env file for persistence.\n"
                "=" * 70 + "\n",
                file=sys.stderr,
            )
        return self

    # --- Convenience properties that parse CSV strings into lists ---

    @property
    def pii_entities_list(self) -> list[str]:
        return [e.strip() for e in self.pii_entities.split(",") if e.strip()]

    @property
    def prompt_classification_categories_list(self) -> list[str]:
        return [c.strip() for c in self.prompt_classification_categories.split(",") if c.strip()]

    @property
    def shadow_ai_known_domains_list(self) -> list[str]:
        return [d.strip() for d in self.shadow_ai_known_domains.split(",") if d.strip()]

    @property
    def cors_origins_list(self) -> list[str]:
        if not self.cors_origins.strip():
            return []
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def blocked_models_list(self) -> list[str]:
        if not self.blocked_models.strip():
            return []
        return [m.strip() for m in self.blocked_models.split(",") if m.strip()]

    @property
    def allowed_models_list(self) -> list[str]:
        if not self.allowed_models.strip():
            return []
        return [m.strip() for m in self.allowed_models.split(",") if m.strip()]

    def log_config(self) -> None:
        """Log all non-secret configuration values at startup."""
        safe_keys = {
            "host", "port", "workers", "log_level", "database_url",
            "require_auth", "pii_enabled", "pii_score_threshold",
            "pii_default_action", "pii_entities",
            "prompt_classification_enabled", "prompt_classification_categories",
            "prompt_injection_enabled", "prompt_injection_action",
            "prompt_injection_sensitivity", "shadow_ai_enabled",
            "shadow_ai_known_domains", "shadow_ai_alert_on_unknown",
            "inventory_enabled", "inventory_auto_register",
            "policies_enabled", "max_prompt_tokens", "default_model_policy",
            "rate_limit_enabled", "rate_limit_requests_per_minute",
            "rate_limit_tokens_per_minute", "audit_retention_days",
            "audit_export_format", "lineage_enabled", "simulation_batch_size",
        }
        logger.info("AegisGate configuration:")
        for key in sorted(safe_keys):
            logger.info("  %s = %s", key, getattr(self, key))


def get_settings() -> Settings:
    """Factory that creates and validates settings. Call once at startup."""
    return Settings()  # type: ignore[call-arg]
