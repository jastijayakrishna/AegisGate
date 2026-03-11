"""
Drop-in Anthropic client wrapper.

Transparently routes all API calls through AegisGate's privacy pipeline.

Usage:
    # Before (standard Anthropic)
    from anthropic import Anthropic
    client = Anthropic(api_key="sk-ant-...")

    # After (AegisGate — one import change)
    from aegisgate_sdk import Anthropic
    client = Anthropic()

    # Same API, zero code changes
    message = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Patient John Smith needs..."}],
    )
"""

from __future__ import annotations

from typing import Any

from aegisgate_sdk._config import get_config

try:
    from anthropic import Anthropic as _BaseAnthropic, AsyncAnthropic as _BaseAsyncAnthropic
except ImportError:
    raise ImportError(
        "The 'anthropic' package is required to use the AegisGate Anthropic wrapper. "
        "Install it with: pip install anthropic"
    )


class Anthropic(_BaseAnthropic):
    """
    AegisGate-wrapped Anthropic client.

    All requests are routed through AegisGate's proxy, which applies
    PII detection, stripping/masking, and policy enforcement before
    forwarding to Anthropic.

    Parameters
    ----------
    aegis_url : str | None
        AegisGate gateway URL. Defaults to AEGISGATE_URL env var.
    aegis_key : str | None
        AegisGate API key. Defaults to AEGISGATE_API_KEY env var.
    **kwargs
        All other arguments passed to anthropic.Anthropic().
    """

    def __init__(
        self,
        *,
        aegis_url: str | None = None,
        aegis_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        config = get_config()
        url = aegis_url or config.resolve_url()

        kwargs.setdefault("base_url", f"{url.rstrip('/')}/proxy/anthropic")

        key = aegis_key or config.resolve_api_key()
        if key:
            kwargs.setdefault("api_key", key)

        if not kwargs.get("api_key"):
            kwargs["api_key"] = "aegis-no-auth"

        kwargs.setdefault("timeout", config.timeout)

        super().__init__(**kwargs)


class AsyncAnthropic(_BaseAsyncAnthropic):
    """
    Async AegisGate-wrapped Anthropic client.
    """

    def __init__(
        self,
        *,
        aegis_url: str | None = None,
        aegis_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        config = get_config()
        url = aegis_url or config.resolve_url()

        kwargs.setdefault("base_url", f"{url.rstrip('/')}/proxy/anthropic")

        key = aegis_key or config.resolve_api_key()
        if key:
            kwargs.setdefault("api_key", key)

        if not kwargs.get("api_key"):
            kwargs["api_key"] = "aegis-no-auth"

        kwargs.setdefault("timeout", config.timeout)

        super().__init__(**kwargs)
