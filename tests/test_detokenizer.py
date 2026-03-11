"""Tests for src.pipeline.detokenizer."""

import pytest

from src.pipeline.detokenizer import detokenize, detokenize_stream, flush_buffer
from src.pipeline.tokenizer import TokenMap


def _make_map(request_id: str = "req-test", **entries: dict) -> TokenMap:
    """Helper to quickly build a TokenMap with entries.

    Usage::

        tm = _make_map(PERSON_1="John Smith", US_SSN_1="123-45-6789")
    """
    tm = TokenMap(request_id=request_id)
    for label, value in entries.items():
        # Parse label like PERSON_1 → entity_type=PERSON, value=value
        parts = label.rsplit("_", 1)
        entity_type = parts[0]
        tm.get_or_create(entity_type, value)
    return tm


class TestDetokenize:
    """Test suite for full-text detokenization."""

    def test_basic_replacement(self):
        tm = _make_map(PERSON_1="John Smith")
        text = "[PERSON_1] signed the contract."
        result = detokenize(text, tm)
        assert result == "John Smith signed the contract."

    def test_multiple_tokens(self):
        tm = _make_map(PERSON_1="John Smith", US_SSN_1="123-45-6789")
        text = "[PERSON_1] has SSN [US_SSN_1]."
        result = detokenize(text, tm)
        assert result == "John Smith has SSN 123-45-6789."

    def test_repeated_token(self):
        tm = _make_map(PERSON_1="John Smith")
        text = "[PERSON_1] called. Later [PERSON_1] responded."
        result = detokenize(text, tm)
        assert result == "John Smith called. Later John Smith responded."

    def test_unknown_token_preserved(self):
        tm = _make_map(PERSON_1="John Smith")
        text = "[PERSON_1] met [UNKNOWN_1]."
        result = detokenize(text, tm)
        assert result == "John Smith met [UNKNOWN_1]."

    def test_no_tokens_passthrough(self):
        tm = _make_map(PERSON_1="John Smith")
        text = "No tokens here."
        result = detokenize(text, tm)
        assert result == "No tokens here."

    def test_empty_text(self):
        tm = _make_map(PERSON_1="John Smith")
        assert detokenize("", tm) == ""

    def test_empty_map(self):
        tm = TokenMap(request_id="req-empty")
        assert detokenize("[PERSON_1] hello", tm) == "[PERSON_1] hello"

    def test_round_trip(self):
        """tokenize → detokenize should recover the original text."""
        from src.pipeline.tokenizer import tokenize

        original = "John Smith called Jane Doe about contract #123-45-6789."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "redacted_text": "John Smith"},
            {"entity_type": "PERSON", "start": 18, "end": 26, "redacted_text": "Jane Doe"},
            {"entity_type": "US_SSN", "start": 43, "end": 54, "redacted_text": "123-45-6789"},
        ]
        tokenized, tm = tokenize(original, entities, "req-roundtrip")
        recovered = detokenize(tokenized, tm)
        assert recovered == original


class TestDetokenizeStream:
    """Test suite for streaming detokenization."""

    def test_complete_token_in_single_chunk(self):
        tm = _make_map(PERSON_1="John Smith")
        output, buffer = detokenize_stream("[PERSON_1] said hi.", tm, "")
        assert "John Smith" in output
        assert buffer == ""

    def test_token_split_across_chunks(self):
        tm = _make_map(PERSON_1="John Smith")

        # Chunk 1: partial token
        out1, buf1 = detokenize_stream("Hello [PERS", tm, "")
        # The partial token should be buffered
        assert "[PERS" not in out1 or buf1 != ""

        # Chunk 2: rest of token
        out2, buf2 = detokenize_stream("ON_1] world", tm, buf1)
        combined = out1 + out2
        assert "John Smith" in combined
        assert buf2 == ""

    def test_no_tokens_passthrough(self):
        tm = _make_map(PERSON_1="John Smith")
        output, buffer = detokenize_stream("Hello world", tm, "")
        assert output == "Hello world"
        assert buffer == ""

    def test_empty_chunk(self):
        tm = _make_map(PERSON_1="John Smith")
        output, buffer = detokenize_stream("", tm, "")
        assert output == ""
        assert buffer == ""

    def test_buffer_flush(self):
        tm = _make_map(PERSON_1="John Smith")
        # Incomplete token in buffer at end of stream
        result = flush_buffer("[PERS", tm)
        # Should return the buffer as-is since it can't complete the token
        assert result == "[PERS"

    def test_buffer_flush_with_complete_token(self):
        tm = _make_map(PERSON_1="John Smith")
        result = flush_buffer("[PERSON_1]", tm)
        assert result == "John Smith"

    def test_empty_buffer_flush(self):
        tm = _make_map(PERSON_1="John Smith")
        assert flush_buffer("", tm) == ""

    def test_empty_map_passthrough(self):
        tm = TokenMap(request_id="req-empty")
        output, buffer = detokenize_stream("[PERSON_1] hello", tm, "")
        assert output == "[PERSON_1] hello"
        assert buffer == ""

    def test_multiple_chunks_no_tokens(self):
        tm = _make_map(PERSON_1="John Smith")
        chunks = ["Hello ", "world ", "no tokens"]
        buffer = ""
        output_parts = []
        for chunk in chunks:
            out, buffer = detokenize_stream(chunk, tm, buffer)
            output_parts.append(out)
        full = "".join(output_parts)
        assert full == "Hello world no tokens"

    def test_consecutive_tokens(self):
        tm = _make_map(PERSON_1="John", PERSON_2="Jane")
        output, buffer = detokenize_stream("[PERSON_1] and [PERSON_2]", tm, "")
        assert "John" in output
        assert "Jane" in output
