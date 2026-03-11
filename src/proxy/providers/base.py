"""
Abstract base class for AI provider implementations.

Each provider knows how to:
  - Construct upstream URLs
  - Inject authentication headers
  - Extract model names and token counts from requests/responses
  - Handle provider-specific streaming formats
"""

from __future__ import annotations

import abc
from typing import Any


class BaseProvider(abc.ABC):
    """Interface that every AI provider adapter must implement."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short lowercase identifier, e.g. 'openai', 'anthropic'."""

    @property
    @abc.abstractmethod
    def base_url(self) -> str:
        """Upstream base URL for the provider's API."""

    @abc.abstractmethod
    def build_upstream_url(self, path: str) -> str:
        """
        Translate the incoming proxy path to the full upstream URL.
        e.g. /proxy/openai/v1/chat/completions -> https://api.openai.com/v1/chat/completions
        """

    @abc.abstractmethod
    def inject_auth_headers(self, headers: dict[str, str], api_key: str) -> dict[str, str]:
        """Add provider-specific auth headers, stripping proxy-internal ones."""

    @abc.abstractmethod
    def extract_model(self, body: dict[str, Any]) -> str:
        """Extract the model identifier from the request body."""

    @abc.abstractmethod
    def extract_prompt_text(self, body: dict[str, Any]) -> str:
        """Extract the full prompt / messages text for scanning."""

    @abc.abstractmethod
    def extract_token_counts(self, response_body: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
        """
        Extract (prompt_tokens, completion_tokens, total_tokens) from the
        provider's response body. Any may be None if unavailable.
        """

    @abc.abstractmethod
    def is_streaming_request(self, body: dict[str, Any]) -> bool:
        """Return True if the request asks for streaming."""

    def strip_proxy_headers(self, headers: dict[str, str]) -> dict[str, str]:
        """Remove headers that should not be forwarded upstream."""
        skip = {
            "host", "x-api-key", "content-length",
            "transfer-encoding", "connection",
        }
        return {k: v for k, v in headers.items() if k.lower() not in skip}
