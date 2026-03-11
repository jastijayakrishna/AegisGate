"""
Drop-in OpenAI client wrapper.

Transparently routes all API calls through AegisGate's privacy pipeline.

Usage:
    # Before (standard OpenAI)
    from openai import OpenAI
    client = OpenAI(api_key="sk-...")

    # After (AegisGate — one import change)
    from aegisgate_sdk import OpenAI
    client = OpenAI()

    # Same API, zero code changes
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": "Patient John Smith needs..."}],
    )
    # PII is automatically stripped/masked before reaching OpenAI
"""

from __future__ import annotations

from typing import Any

from aegisgate_sdk._config import get_config

try:
    from openai import OpenAI as _BaseOpenAI, AsyncOpenAI as _BaseAsyncOpenAI
except ImportError:
    raise ImportError(
        "The 'openai' package is required to use the AegisGate OpenAI wrapper. "
        "Install it with: pip install openai"
    )


class OpenAI(_BaseOpenAI):
    """
    AegisGate-wrapped OpenAI client.

    All requests are routed through AegisGate's proxy, which applies
    PII detection, stripping/masking, and policy enforcement before
    forwarding to OpenAI.

    Parameters
    ----------
    aegis_url : str | None
        AegisGate gateway URL. Defaults to AEGISGATE_URL env var
        or http://localhost:8080.
    aegis_key : str | None
        AegisGate API key. Defaults to AEGISGATE_API_KEY env var.
    **kwargs
        All other arguments passed to openai.OpenAI().
        Note: api_key is not required if AegisGate has the provider
        key configured server-side.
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

        # Route through AegisGate proxy
        kwargs.setdefault("base_url", f"{url.rstrip('/')}/proxy/openai/v1")

        # Use AegisGate key as the bearer token for proxy auth.
        # The server has the real OpenAI key configured.
        key = aegis_key or config.resolve_api_key()
        if key:
            kwargs.setdefault("api_key", key)

        # If no API key at all, set a placeholder so the client doesn't error.
        # AegisGate with REQUIRE_AUTH=false doesn't need one.
        if not kwargs.get("api_key"):
            kwargs["api_key"] = "aegis-no-auth"

        kwargs.setdefault("timeout", config.timeout)

        super().__init__(**kwargs)


class AsyncOpenAI(_BaseAsyncOpenAI):
    """
    Async AegisGate-wrapped OpenAI client.

    Same as OpenAI but for async usage with asyncio/trio.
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

        kwargs.setdefault("base_url", f"{url.rstrip('/')}/proxy/openai/v1")

        key = aegis_key or config.resolve_api_key()
        if key:
            kwargs.setdefault("api_key", key)

        if not kwargs.get("api_key"):
            kwargs["api_key"] = "aegis-no-auth"

        kwargs.setdefault("timeout", config.timeout)

        super().__init__(**kwargs)
