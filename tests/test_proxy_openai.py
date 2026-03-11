"""Tests for the OpenAI provider adapter."""

from __future__ import annotations

import pytest

from src.proxy.providers.openai_provider import OpenAIProvider


@pytest.fixture
def provider() -> OpenAIProvider:
    return OpenAIProvider()


# -----------------------------------------------------------------------
# extract_model
# -----------------------------------------------------------------------

class TestExtractModel:
    def test_extract_model_from_body(self, provider: OpenAIProvider) -> None:
        body = {"model": "gpt-4o-mini", "messages": []}
        assert provider.extract_model(body) == "gpt-4o-mini"

    def test_extract_model_missing_defaults_to_unknown(self, provider: OpenAIProvider) -> None:
        body = {"messages": []}
        assert provider.extract_model(body) == "unknown"


# -----------------------------------------------------------------------
# extract_prompt_text
# -----------------------------------------------------------------------

class TestExtractPromptText:
    def test_chat_completions_messages(self, provider: OpenAIProvider) -> None:
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello!"},
            ],
        }
        text = provider.extract_prompt_text(body)
        assert "You are a helpful assistant." in text
        assert "Hello!" in text

    def test_completions_prompt_string(self, provider: OpenAIProvider) -> None:
        body = {"model": "gpt-3.5-turbo-instruct", "prompt": "Once upon a time"}
        text = provider.extract_prompt_text(body)
        assert text == "Once upon a time"

    def test_completions_prompt_list(self, provider: OpenAIProvider) -> None:
        body = {"model": "gpt-3.5-turbo-instruct", "prompt": ["Hello", "World"]}
        text = provider.extract_prompt_text(body)
        assert "Hello" in text
        assert "World" in text

    def test_empty_body_returns_empty_string(self, provider: OpenAIProvider) -> None:
        body = {"model": "gpt-4o"}
        text = provider.extract_prompt_text(body)
        assert text == ""

    def test_multimodal_messages(self, provider: OpenAIProvider) -> None:
        body = {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
                    ],
                }
            ],
        }
        text = provider.extract_prompt_text(body)
        assert "What is in this image?" in text


# -----------------------------------------------------------------------
# extract_token_counts
# -----------------------------------------------------------------------

class TestExtractTokenCounts:
    def test_extract_usage(self, provider: OpenAIProvider) -> None:
        response = {
            "usage": {
                "prompt_tokens": 25,
                "completion_tokens": 50,
                "total_tokens": 75,
            }
        }
        prompt, completion, total = provider.extract_token_counts(response)
        assert prompt == 25
        assert completion == 50
        assert total == 75

    def test_missing_usage_returns_nones(self, provider: OpenAIProvider) -> None:
        response = {"id": "chatcmpl-123", "choices": []}
        prompt, completion, total = provider.extract_token_counts(response)
        assert prompt is None
        assert completion is None
        assert total is None


# -----------------------------------------------------------------------
# build_upstream_url
# -----------------------------------------------------------------------

class TestBuildUpstreamUrl:
    def test_basic_path(self, provider: OpenAIProvider) -> None:
        url = provider.build_upstream_url("/v1/chat/completions")
        assert url == "https://api.openai.com/v1/chat/completions"

    def test_path_without_leading_slash(self, provider: OpenAIProvider) -> None:
        url = provider.build_upstream_url("v1/completions")
        assert url == "https://api.openai.com/v1/completions"

    def test_embeddings_path(self, provider: OpenAIProvider) -> None:
        url = provider.build_upstream_url("/v1/embeddings")
        assert url == "https://api.openai.com/v1/embeddings"


# -----------------------------------------------------------------------
# is_streaming_request
# -----------------------------------------------------------------------

class TestIsStreamingRequest:
    def test_stream_true(self, provider: OpenAIProvider) -> None:
        assert provider.is_streaming_request({"stream": True}) is True

    def test_stream_false(self, provider: OpenAIProvider) -> None:
        assert provider.is_streaming_request({"stream": False}) is False

    def test_stream_missing(self, provider: OpenAIProvider) -> None:
        assert provider.is_streaming_request({"model": "gpt-4o"}) is False


# -----------------------------------------------------------------------
# inject_auth_headers
# -----------------------------------------------------------------------

class TestInjectAuthHeaders:
    def test_adds_bearer_token(self, provider: OpenAIProvider) -> None:
        headers = {"Content-Type": "application/json", "User-Agent": "test"}
        result = provider.inject_auth_headers(headers, "sk-test-key-123")
        assert result["Authorization"] == "Bearer sk-test-key-123"
        assert result["Content-Type"] == "application/json"

    def test_strips_proxy_headers(self, provider: OpenAIProvider) -> None:
        headers = {
            "host": "aegisgate.local",
            "x-api-key": "ag_key_123",
            "content-length": "100",
            "User-Agent": "test-agent",
        }
        result = provider.inject_auth_headers(headers, "sk-test")
        assert "host" not in result
        assert "x-api-key" not in result
        assert "content-length" not in result
        assert "User-Agent" in result
