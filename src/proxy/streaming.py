"""
SSE (Server-Sent Events) streaming handler.

Proxies streaming responses from upstream AI providers back to the client
while collecting chunk data for post-response logging and scanning.

Supports detokenization of streamed responses — tokens like ``[PERSON_1]``
split across SSE chunks are buffered and replaced correctly.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, AsyncIterator

import httpx
from starlette.responses import StreamingResponse

if TYPE_CHECKING:
    from src.pipeline.semantic_replacer import SubstitutionMap
    from src.pipeline.tokenizer import TokenMap

logger = logging.getLogger("aegisgate.streaming")


async def stream_response(
    upstream_response: httpx.Response,
) -> AsyncIterator[bytes]:
    """
    Yield SSE chunks from the upstream response.

    Iterates over the raw byte stream and yields each line as-is,
    preserving the SSE format expected by clients.
    """
    try:
        async for chunk in upstream_response.aiter_bytes():
            yield chunk
    except httpx.StreamClosed:
        logger.debug("Upstream stream closed")
    except Exception:
        logger.exception("Error while streaming upstream response")
    finally:
        await upstream_response.aclose()


def create_streaming_response(
    upstream_response: httpx.Response,
    extra_headers: dict[str, str] | None = None,
) -> StreamingResponse:
    """
    Wrap an upstream streaming response in a Starlette StreamingResponse.
    Preserves content-type and adds any extra headers.
    """
    headers = dict(extra_headers or {})
    content_type = upstream_response.headers.get("content-type", "text/event-stream")

    return StreamingResponse(
        content=stream_response(upstream_response),
        status_code=upstream_response.status_code,
        media_type=content_type,
        headers=headers,
    )


# -----------------------------------------------------------------------
# Detokenizing stream
# -----------------------------------------------------------------------


async def detokenizing_stream(
    upstream_response: httpx.Response,
    token_map: "TokenMap",
    provider_name: str,
) -> AsyncIterator[bytes]:
    """Yield SSE chunks with tokens replaced by original values.

    Handles tokens that are split across chunk boundaries by buffering
    incomplete token prefixes until the next chunk arrives.
    """
    from src.pipeline.detokenizer import detokenize_stream, flush_buffer

    buffer = ""

    try:
        async for raw_chunk in upstream_response.aiter_lines():
            line = raw_chunk.strip()

            # Pass through empty lines and non-data lines as-is
            if not line or not line.startswith("data: "):
                yield (raw_chunk + "\n").encode("utf-8") if raw_chunk else b"\n"
                continue

            data_str = line[6:]  # strip "data: "

            # Pass through [DONE] sentinel
            if data_str.strip() == "[DONE]":
                # Flush any remaining buffer
                if buffer:
                    flushed = flush_buffer(buffer, token_map)
                    if flushed:
                        logger.debug("Flushed remaining buffer: %s", flushed[:50])
                yield (raw_chunk + "\n").encode("utf-8")
                continue

            # Try to parse and detokenize the text content
            try:
                chunk_data = json.loads(data_str)
                text_content = _extract_stream_text(chunk_data, provider_name)

                if text_content:
                    output, buffer = detokenize_stream(text_content, token_map, buffer)
                    if output:
                        _inject_stream_text(chunk_data, output, provider_name)
                        yield f"data: {json.dumps(chunk_data)}\n".encode("utf-8")
                    # If output is empty, the text is being buffered — don't yield yet
                    elif not output and not buffer:
                        # Both empty means empty input — yield original
                        yield (raw_chunk + "\n").encode("utf-8")
                else:
                    # No text to detokenize — pass through as-is
                    yield (raw_chunk + "\n").encode("utf-8")

            except (json.JSONDecodeError, ValueError):
                # Can't parse — pass through as-is
                yield (raw_chunk + "\n").encode("utf-8")

    except httpx.StreamClosed:
        logger.debug("Upstream stream closed")
    except Exception:
        logger.exception("Error while detokenizing stream")
    finally:
        # Flush any remaining buffer
        if buffer:
            flushed = flush_buffer(buffer, token_map)
            if flushed:
                logger.debug("Stream end: flushing buffer (%d chars)", len(flushed))
        await upstream_response.aclose()


def create_detokenizing_streaming_response(
    upstream_response: httpx.Response,
    token_map: "TokenMap",
    provider_name: str,
    extra_headers: dict[str, str] | None = None,
) -> StreamingResponse:
    """Wrap an upstream streaming response with detokenization."""
    headers = dict(extra_headers or {})
    content_type = upstream_response.headers.get("content-type", "text/event-stream")

    return StreamingResponse(
        content=detokenizing_stream(upstream_response, token_map, provider_name),
        status_code=upstream_response.status_code,
        media_type=content_type,
        headers=headers,
    )


# -----------------------------------------------------------------------
# Text extraction/injection helpers for SSE chunks
# -----------------------------------------------------------------------


def _extract_stream_text(chunk: dict[str, Any], provider: str) -> str | None:
    """Extract text content from an SSE chunk."""
    if provider == "openai":
        choices = chunk.get("choices", [])
        for choice in choices:
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                return content
    elif provider == "anthropic":
        if chunk.get("type") == "content_block_delta":
            delta = chunk.get("delta", {})
            return delta.get("text")
    return None


def _inject_stream_text(chunk: dict[str, Any], text: str, provider: str) -> None:
    """Replace the text content in an SSE chunk (in-place)."""
    if provider == "openai":
        choices = chunk.get("choices", [])
        for choice in choices:
            delta = choice.get("delta", {})
            if "content" in delta:
                delta["content"] = text
    elif provider == "anthropic":
        if chunk.get("type") == "content_block_delta":
            delta = chunk.get("delta", {})
            if "text" in delta:
                delta["text"] = text


# -----------------------------------------------------------------------
# Semantic desubstituting stream (CAPE v2)
# -----------------------------------------------------------------------


async def semantic_desubstituting_stream(
    upstream_response: httpx.Response,
    sub_map: "SubstitutionMap",
    provider_name: str,
) -> AsyncIterator[bytes]:
    """Yield SSE chunks with fake PII values replaced by originals.

    Uses Aho-Corasick streaming automaton for O(n) replacement that
    correctly handles fake values split across chunk boundaries.
    """
    streamer = sub_map.build_desubstitution_streamer()

    try:
        async for raw_chunk in upstream_response.aiter_lines():
            line = raw_chunk.strip()

            # Pass through empty lines and non-data lines as-is
            if not line or not line.startswith("data: "):
                yield (raw_chunk + "\n").encode("utf-8") if raw_chunk else b"\n"
                continue

            data_str = line[6:]  # strip "data: "

            # Pass through [DONE] sentinel
            if data_str.strip() == "[DONE]":
                # Flush any remaining buffer from the streamer
                flushed = streamer.flush()
                if flushed:
                    logger.debug("Flushed semantic desubstitution buffer: %s", flushed[:50])
                yield (raw_chunk + "\n").encode("utf-8")
                continue

            # Try to parse and desubstitute the text content
            try:
                chunk_data = json.loads(data_str)
                text_content = _extract_stream_text(chunk_data, provider_name)

                if text_content:
                    output = streamer.feed(text_content)
                    if output:
                        _inject_stream_text(chunk_data, output, provider_name)
                        yield f"data: {json.dumps(chunk_data)}\n".encode("utf-8")
                    # If output is empty, text is being buffered — don't yield yet
                    elif not output:
                        # Check if this is truly empty input vs buffering
                        pass
                else:
                    # No text to desubstitute — pass through as-is
                    yield (raw_chunk + "\n").encode("utf-8")

            except (json.JSONDecodeError, ValueError):
                yield (raw_chunk + "\n").encode("utf-8")

    except httpx.StreamClosed:
        logger.debug("Upstream stream closed")
    except Exception:
        logger.exception("Error while desubstituting stream")
    finally:
        # Flush any remaining buffer
        flushed = streamer.flush()
        if flushed:
            logger.debug("Stream end: flushing semantic buffer (%d chars)", len(flushed))
        await upstream_response.aclose()


def create_semantic_desubstituting_streaming_response(
    upstream_response: httpx.Response,
    sub_map: "SubstitutionMap",
    provider_name: str,
    extra_headers: dict[str, str] | None = None,
) -> StreamingResponse:
    """Wrap an upstream streaming response with semantic desubstitution."""
    headers = dict(extra_headers or {})
    content_type = upstream_response.headers.get("content-type", "text/event-stream")

    return StreamingResponse(
        content=semantic_desubstituting_stream(upstream_response, sub_map, provider_name),
        status_code=upstream_response.status_code,
        media_type=content_type,
        headers=headers,
    )


# -----------------------------------------------------------------------
# Post-stream analysis helpers (unchanged)
# -----------------------------------------------------------------------


def collect_streaming_text(chunks: list[dict[str, Any]], provider: str) -> str:
    """
    Reconstruct the full response text from collected SSE chunks.

    Different providers use different chunk structures:
      - OpenAI: choices[0].delta.content
      - Anthropic: content_block_delta.delta.text
    """
    parts: list[str] = []

    for chunk in chunks:
        if provider == "openai":
            choices = chunk.get("choices", [])
            for choice in choices:
                delta = choice.get("delta", {})
                content = delta.get("content")
                if content:
                    parts.append(content)
        elif provider == "anthropic":
            event_type = chunk.get("type", "")
            if event_type == "content_block_delta":
                delta = chunk.get("delta", {})
                text = delta.get("text")
                if text:
                    parts.append(text)

    return "".join(parts)


def extract_streaming_usage(chunks: list[dict[str, Any]], provider: str) -> tuple[int | None, int | None, int | None]:
    """
    Extract token usage from streaming response chunks.
    Usage info typically appears in the final chunk.
    """
    for chunk in reversed(chunks):
        if provider == "openai":
            usage = chunk.get("usage")
            if usage:
                return (
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                    usage.get("total_tokens"),
                )
        elif provider == "anthropic":
            if chunk.get("type") == "message_delta":
                usage = chunk.get("usage", {})
                output_tokens = usage.get("output_tokens")
                if output_tokens is not None:
                    return None, output_tokens, None
            elif chunk.get("type") == "message_start":
                message = chunk.get("message", {})
                usage = message.get("usage", {})
                input_tokens = usage.get("input_tokens")
                if input_tokens is not None:
                    return input_tokens, None, None

    return None, None, None

