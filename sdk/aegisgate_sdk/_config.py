"""
SDK configuration — reads from environment variables or explicit calls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class AegisConfig:
    """SDK configuration."""

    url: str = ""
    api_key: str = ""
    timeout: float = 120.0
    verify_ssl: bool = True

    def resolve_url(self) -> str:
        """Return the AegisGate URL, falling back to env var and default."""
        return (
            self.url
            or os.environ.get("AEGISGATE_URL", "")
            or "http://localhost:8080"
        )

    def resolve_api_key(self) -> str:
        """Return the AegisGate API key, falling back to env var."""
        return self.api_key or os.environ.get("AEGISGATE_API_KEY", "")


_config = AegisConfig()


def configure(
    url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
    verify_ssl: bool | None = None,
) -> None:
    """
    Configure the AegisGate SDK globally.

    Call this once before creating any client instances.

    Parameters
    ----------
    url : str
        AegisGate gateway URL (e.g., "https://aegis.internal.company.com").
    api_key : str
        AegisGate API key for authentication.
    timeout : float
        Request timeout in seconds.
    verify_ssl : bool
        Whether to verify SSL certificates.
    """
    if url is not None:
        _config.url = url
    if api_key is not None:
        _config.api_key = api_key
    if timeout is not None:
        _config.timeout = timeout
    if verify_ssl is not None:
        _config.verify_ssl = verify_ssl


def get_config() -> AegisConfig:
    """Return the current SDK configuration."""
    return _config
