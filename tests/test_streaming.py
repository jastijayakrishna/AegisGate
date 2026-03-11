"""Tests for the streaming utilities."""

from __future__ import annotations

import pytest

from src.proxy.streaming import collect_streaming_text, extract_streaming_usage


# -----------------------------------------------------------------------
# collect_streaming_text - OpenAI format
# -----------------------------------------------------------------------

class TestCollectStreamingTextOpenAI:
    def test_openai_format(self) -> None:
        chunks = [
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " world"}}]},
            {"choices": [{"delta": {"content": "!"}}]},
            {"choices": [{"delta": {}}]},  # final chunk with no content
        ]
        result = collect_streaming_text(chunks, "openai")
        assert result == "Hello world!"

    def test_openai_empty_chunks(self) -> None:
        result = collect_streaming_text([], "openai")
        assert result == ""

    def test_openai_no_content_key(self) -> None:
        chunks = [
            {"choices": [{"delta": {"role": "assistant"}}]},
        ]
        result = collect_streaming_text(chunks, "openai")
        assert result == ""


# -----------------------------------------------------------------------
# collect_streaming_text - Anthropic format
# -----------------------------------------------------------------------

class TestCollectStreamingTextAnthropic:
    def test_anthropic_format(self) -> None:
        chunks = [
            {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "delta": {"text": "Hello"}},
            {"type": "content_block_delta", "delta": {"text": " there"}},
            {"type": "content_block_stop"},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        ]
        result = collect_streaming_text(chunks, "anthropic")
        assert result == "Hello there"

    def test_anthropic_empty_chunks(self) -> None:
        result = collect_streaming_text([], "anthropic")
        assert result == ""


# -----------------------------------------------------------------------
# extract_streaming_usage - OpenAI format
# -----------------------------------------------------------------------

class TestExtractStreamingUsageOpenAI:
    def test_openai_usage_in_final_chunk(self) -> None:
        chunks = [
            {"choices": [{"delta": {"content": "test"}}]},
            {
                "choices": [{"delta": {}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        ]
        prompt, completion, total = extract_streaming_usage(chunks, "openai")
        assert prompt == 10
        assert completion == 5
        assert total == 15

    def test_openai_no_usage(self) -> None:
        chunks = [{"choices": [{"delta": {"content": "test"}}]}]
        prompt, completion, total = extract_streaming_usage(chunks, "openai")
        assert prompt is None
        assert completion is None
        assert total is None

    def test_empty_chunks(self) -> None:
        prompt, completion, total = extract_streaming_usage([], "openai")
        assert prompt is None
        assert completion is None
        assert total is None
