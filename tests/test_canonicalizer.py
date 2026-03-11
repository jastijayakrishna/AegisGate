"""Tests for src.pipeline.canonicalizer."""

import pytest

from src.pipeline.canonicalizer import canonicalize


class TestCanonicalize:
    """Test suite for text canonicalization."""

    def test_empty_string(self):
        canon, orig = canonicalize("")
        assert canon == ""
        assert orig == ""

    def test_none_like_empty(self):
        # Empty string is handled; None would be a caller bug, but we return ("", "").
        canon, orig = canonicalize("")
        assert canon == ""

    def test_preserves_original(self):
        text = "Hello   World"
        canon, orig = canonicalize(text)
        assert orig == "Hello   World"
        assert canon == "Hello World"

    def test_collapses_spaces(self):
        text = "John    Smith   lives    here"
        canon, _ = canonicalize(text)
        assert canon == "John Smith lives here"

    def test_collapses_tabs(self):
        text = "name\t\tJohn"
        canon, _ = canonicalize(text)
        assert canon == "name John"

    def test_preserves_newlines(self):
        text = "line1\nline2\n\nline3"
        canon, _ = canonicalize(text)
        assert "line1\nline2\n\nline3" == canon

    def test_strips_zero_width_space(self):
        text = "John\u200bSmith"
        canon, _ = canonicalize(text)
        assert canon == "JohnSmith"

    def test_strips_zero_width_joiner(self):
        text = "test\u200dvalue"
        canon, _ = canonicalize(text)
        assert canon == "testvalue"

    def test_strips_byte_order_mark(self):
        text = "\ufeffHello"
        canon, _ = canonicalize(text)
        assert canon == "Hello"

    def test_strips_soft_hyphen(self):
        text = "pro\u00adcess"
        canon, _ = canonicalize(text)
        assert canon == "process"

    def test_unicode_nfc_normalization(self):
        # é as combining sequence (e + combining acute) vs precomposed é
        decomposed = "caf\u0065\u0301"  # e + combining acute accent
        canon, _ = canonicalize(decomposed)
        assert canon == "café"

    def test_combined_normalizations(self):
        text = "  John\u200b   Smith\u200d  \u00adlives  here  "
        canon, orig = canonicalize(text)
        assert orig == text
        assert "John" in canon
        assert "Smith" in canon
        # No double spaces
        assert "  " not in canon.strip()

    def test_plain_text_unchanged(self):
        text = "Hello World"
        canon, _ = canonicalize(text)
        assert canon == "Hello World"
