"""
OpenAI-compatible provider adapter.

Handles request/response translation for the OpenAI API, including
chat completions, completions, embeddings, and streaming.
"""

from __future__ import annotations

import json
from typing import Any

from src.proxy.providers.base import BaseProvider


class OpenAIProvider(BaseProvider):
    """Adapter for the OpenAI (and OpenAI-compatible) API."""

    @property
    def name(self) -> str:
        return "openai"

    @property
    def base_url(self) -> str:
        return "https://api.openai.com"

    def build_upstream_url(self, path: str) -> str:
        # path arrives as e.g. "/v1/chat/completions"
        clean = path.lstrip("/")
        return f"{self.base_url}/{clean}"

    def inject_auth_headers(self, headers: dict[str, str], api_key: str) -> dict[str, str]:
        cleaned = self.strip_proxy_headers(headers)
        cleaned["Authorization"] = f"Bearer {api_key}"
        cleaned.setdefault("Content-Type", "application/json")
        return cleaned

    def extract_model(self, body: dict[str, Any]) -> str:
        return body.get("model", "unknown")

    def extract_prompt_text(self, body: dict[str, Any]) -> str:
        """
        Extract text from OpenAI-format request bodies.
        Handles: chat completions (messages array), completions (prompt string),
        and embeddings (input string or list).
        """
        parts: list[str] = []

        # Chat completions format
        messages = body.get("messages")
        if messages and isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content", "")
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    # Multi-modal messages (text + image_url parts)
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            parts.append(part.get("text", ""))
            return "\n".join(parts)

        # Completions format
        prompt = body.get("prompt")
        if prompt:
            if isinstance(prompt, str):
                return prompt
            if isinstance(prompt, list):
                return "\n".join(str(p) for p in prompt)

        # Embeddings format
        inp = body.get("input")
        if inp:
            if isinstance(inp, str):
                return inp
            if isinstance(inp, list):
                return "\n".join(str(i) for i in inp)

        return ""

    def extract_token_counts(self, response_body: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
        usage = response_body.get("usage")
        if not usage or not isinstance(usage, dict):
            return None, None, None
        return (
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            usage.get("total_tokens"),
        )

    def is_streaming_request(self, body: dict[str, Any]) -> bool:
        return body.get("stream", False) is True

    def extract_response_text(self, response_body: dict[str, Any]) -> str:
        """Extract assistant response text from a non-streaming response."""
        choices = response_body.get("choices", [])
        parts: list[str] = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            # Chat completions
            message = choice.get("message")
            if message and isinstance(message, dict):
                parts.append(message.get("content", "") or "")
            # Completions
            text = choice.get("text")
            if text:
                parts.append(text)
        return "\n".join(parts)

    @staticmethod
    def parse_sse_chunk(chunk_data: str) -> dict[str, Any] | None:
        """Parse a single SSE data chunk from OpenAI streaming."""
        if chunk_data.strip() == "[DONE]":
            return None
        try:
            return json.loads(chunk_data)
        except (json.JSONDecodeError, ValueError):
            return None
