"""
Anthropic provider adapter.

Handles request/response translation for the Anthropic Messages API,
including streaming via SSE.
"""

from __future__ import annotations

import json
from typing import Any

from src.proxy.providers.base import BaseProvider


class AnthropicProvider(BaseProvider):
    """Adapter for the Anthropic Messages API."""

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def base_url(self) -> str:
        return "https://api.anthropic.com"

    def build_upstream_url(self, path: str) -> str:
        clean = path.lstrip("/")
        return f"{self.base_url}/{clean}"

    def inject_auth_headers(self, headers: dict[str, str], api_key: str) -> dict[str, str]:
        cleaned = self.strip_proxy_headers(headers)
        cleaned["x-api-key"] = api_key
        cleaned["anthropic-version"] = headers.get("anthropic-version", "2023-06-01")
        cleaned.setdefault("Content-Type", "application/json")
        return cleaned

    def extract_model(self, body: dict[str, Any]) -> str:
        return body.get("model", "unknown")

    def extract_prompt_text(self, body: dict[str, Any]) -> str:
        """
        Extract text from Anthropic Messages API format.
        Handles system prompt + messages array with text/image content blocks.
        """
        parts: list[str] = []

        # System prompt (string or list of content blocks)
        system = body.get("system")
        if system:
            if isinstance(system, str):
                parts.append(system)
            elif isinstance(system, list):
                for block in system:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))

        # Messages array
        messages = body.get("messages", [])
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content", "")
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            parts.append(block.get("text", ""))

        return "\n".join(parts)

    def extract_token_counts(self, response_body: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
        usage = response_body.get("usage")
        if not usage or not isinstance(usage, dict):
            return None, None, None
        prompt_tokens = usage.get("input_tokens")
        completion_tokens = usage.get("output_tokens")
        total = None
        if prompt_tokens is not None and completion_tokens is not None:
            total = prompt_tokens + completion_tokens
        return prompt_tokens, completion_tokens, total

    def is_streaming_request(self, body: dict[str, Any]) -> bool:
        return body.get("stream", False) is True

    def extract_response_text(self, response_body: dict[str, Any]) -> str:
        """Extract assistant response text from a non-streaming response."""
        content = response_body.get("content", [])
        parts: list[str] = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
        return "\n".join(parts)

    @staticmethod
    def parse_sse_chunk(chunk_data: str) -> dict[str, Any] | None:
        """Parse a single SSE data chunk from Anthropic streaming."""
        try:
            return json.loads(chunk_data)
        except (json.JSONDecodeError, ValueError):
            return None
