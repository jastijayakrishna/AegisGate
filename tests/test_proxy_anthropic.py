"""Tests for the Anthropic provider adapter."""

from __future__ import annotations

import pytest

from src.proxy.providers.anthropic_provider import AnthropicProvider


@pytest.fixture
def provider() -> AnthropicProvider:
    return AnthropicProvider()


# -----------------------------------------------------------------------
# extract_model
# -----------------------------------------------------------------------

class TestExtractModel:
    def test_extract_model_from_body(self, provider: AnthropicProvider) -> None:
        body = {"model": "claude-3-opus-20240229", "messages": []}
        assert provider.extract_model(body) == "claude-3-opus-20240229"

    def test_extract_model_missing_defaults_to_unknown(self, provider: AnthropicProvider) -> None:
        body = {"messages": []}
        assert provider.extract_model(body) == "unknown"


# -----------------------------------------------------------------------
# extract_prompt_text
# -----------------------------------------------------------------------

class TestExtractPromptText:
    def test_includes_system_prompt_and_messages(self, provider: AnthropicProvider) -> None:
        body = {
            "model": "claude-3-opus-20240229",
            "system": "You are a helpful assistant.",
            "messages": [
                {"role": "user", "content": "What is the capital of France?"},
            ],
        }
        text = provider.extract_prompt_text(body)
        assert "You are a helpful assistant." in text
        assert "What is the capital of France?" in text

    def test_system_as_content_blocks(self, provider: AnthropicProvider) -> None:
        body = {
            "model": "claude-3-opus-20240229",
            "system": [
                {"type": "text", "text": "System instructions here."},
            ],
            "messages": [
                {"role": "user", "content": "Hello"},
            ],
        }
        text = provider.extract_prompt_text(body)
        assert "System instructions here." in text
        assert "Hello" in text

    def test_multimodal_content_blocks(self, provider: AnthropicProvider) -> None:
        body = {
            "model": "claude-3-opus-20240229",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image."},
                        {"type": "image", "source": {"data": "base64data"}},
                    ],
                }
            ],
        }
        text = provider.extract_prompt_text(body)
        assert "Describe this image." in text

    def test_empty_body(self, provider: AnthropicProvider) -> None:
        body = {"model": "claude-3-opus-20240229"}
        text = provider.extract_prompt_text(body)
        assert text == ""


# -----------------------------------------------------------------------
# extract_token_counts
# -----------------------------------------------------------------------

class TestExtractTokenCounts:
    def test_maps_input_output_tokens(self, provider: AnthropicProvider) -> None:
        response = {
            "usage": {
                "input_tokens": 100,
                "output_tokens": 200,
            }
        }
        prompt, completion, total = provider.extract_token_counts(response)
        assert prompt == 100
        assert completion == 200
        assert total == 300

    def test_missing_usage(self, provider: AnthropicProvider) -> None:
        response = {"id": "msg_123", "content": []}
        prompt, completion, total = provider.extract_token_counts(response)
        assert prompt is None
        assert completion is None
        assert total is None


# -----------------------------------------------------------------------
# build_upstream_url
# -----------------------------------------------------------------------

class TestBuildUpstreamUrl:
    def test_messages_path(self, provider: AnthropicProvider) -> None:
        url = provider.build_upstream_url("/v1/messages")
        assert url == "https://api.anthropic.com/v1/messages"

    def test_without_leading_slash(self, provider: AnthropicProvider) -> None:
        url = provider.build_upstream_url("v1/messages")
        assert url == "https://api.anthropic.com/v1/messages"


# -----------------------------------------------------------------------
# inject_auth_headers
# -----------------------------------------------------------------------

class TestInjectAuthHeaders:
    def test_adds_x_api_key(self, provider: AnthropicProvider) -> None:
        headers = {"Content-Type": "application/json"}
        result = provider.inject_auth_headers(headers, "sk-ant-test-key")
        assert result["x-api-key"] == "sk-ant-test-key"
        assert "anthropic-version" in result

    def test_preserves_anthropic_version(self, provider: AnthropicProvider) -> None:
        headers = {"anthropic-version": "2024-01-01"}
        result = provider.inject_auth_headers(headers, "sk-ant-test")
        assert result["anthropic-version"] == "2024-01-01"

    def test_default_anthropic_version(self, provider: AnthropicProvider) -> None:
        headers = {}
        result = provider.inject_auth_headers(headers, "sk-ant-test")
        assert result["anthropic-version"] == "2023-06-01"

    def test_strips_proxy_headers(self, provider: AnthropicProvider) -> None:
        headers = {
            "host": "aegisgate.local",
            "x-api-key": "ag_key_123",
            "content-length": "100",
        }
        result = provider.inject_auth_headers(headers, "sk-ant-test")
        assert "host" not in result
        assert result["x-api-key"] == "sk-ant-test"
