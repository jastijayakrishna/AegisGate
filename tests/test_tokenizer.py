"""Tests for src.pipeline.tokenizer."""

import pytest

from src.pipeline.tokenizer import TokenMap, tokenize


class TestTokenMap:
    """Test suite for the TokenMap data structure."""

    def test_creates_sequential_tokens(self):
        tm = TokenMap(request_id="req-001")
        t1 = tm.get_or_create("PERSON", "John Smith")
        t2 = tm.get_or_create("PERSON", "Jane Doe")
        assert t1 == "[PERSON_1]"
        assert t2 == "[PERSON_2]"

    def test_deterministic_reuse_same_value(self):
        """Same entity value always maps to the same token."""
        tm = TokenMap(request_id="req-002")
        t1 = tm.get_or_create("PERSON", "John Smith")
        t2 = tm.get_or_create("PERSON", "John Smith")
        assert t1 == t2 == "[PERSON_1]"

    def test_different_types_independent_counters(self):
        tm = TokenMap(request_id="req-003")
        p = tm.get_or_create("PERSON", "John")
        e = tm.get_or_create("EMAIL_ADDRESS", "john@example.com")
        assert p == "[PERSON_1]"
        assert e == "[EMAIL_ADDRESS_1]"

    def test_reverse_map(self):
        tm = TokenMap(request_id="req-004")
        tm.get_or_create("PERSON", "John Smith")
        tm.get_or_create("US_SSN", "123-45-6789")
        rev = tm.reverse_map
        assert rev["PERSON_1"] == "John Smith"
        assert rev["US_SSN_1"] == "123-45-6789"

    def test_size(self):
        tm = TokenMap(request_id="req-005")
        assert tm.size == 0
        tm.get_or_create("PERSON", "Alice")
        assert tm.size == 1
        tm.get_or_create("PERSON", "Alice")  # reuse — no new entry
        assert tm.size == 1
        tm.get_or_create("PERSON", "Bob")
        assert tm.size == 2

    def test_scope_isolation(self):
        """Two TokenMap instances should have independent namespaces."""
        tm1 = TokenMap(request_id="req-A")
        tm2 = TokenMap(request_id="req-B")
        t1 = tm1.get_or_create("PERSON", "John")
        t2 = tm2.get_or_create("PERSON", "John")
        # Both get [PERSON_1] but they're in separate maps.
        assert t1 == t2 == "[PERSON_1]"
        # But the reverse maps are independent instances.
        assert tm1.reverse_map is not tm2.reverse_map


class TestTokenize:
    """Test suite for the tokenize function."""

    def test_empty_text(self):
        text, tm = tokenize("", [], "req-001")
        assert text == ""
        assert tm.size == 0

    def test_no_entities(self):
        text, tm = tokenize("Hello world", [], "req-001")
        assert text == "Hello world"
        assert tm.size == 0

    def test_single_entity(self):
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "redacted_text": "John Smith"},
        ]
        text, tm = tokenize("John Smith signed the contract.", entities, "req-001")
        assert text == "[PERSON_1] signed the contract."
        assert tm.size == 1
        assert tm.reverse_map["PERSON_1"] == "John Smith"

    def test_deterministic_reuse(self):
        """Same entity value appearing twice → same token."""
        original = "John Smith signed a contract. John Smith approved the payment."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "redacted_text": "John Smith"},
            {"entity_type": "PERSON", "start": 30, "end": 40, "redacted_text": "John Smith"},
        ]
        text, tm = tokenize(original, entities, "req-001")
        assert "[PERSON_1]" in text
        assert text.count("[PERSON_1]") == 2
        assert "[PERSON_2]" not in text
        assert tm.size == 1

    def test_different_entities_different_tokens(self):
        original = "John Smith (SSN: 123-45-6789)"
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "redacted_text": "John Smith"},
            {"entity_type": "US_SSN", "start": 17, "end": 28, "redacted_text": "123-45-6789"},
        ]
        text, tm = tokenize(original, entities, "req-001")
        assert "[PERSON_1]" in text
        assert "[US_SSN_1]" in text
        assert tm.size == 2

    def test_multiple_same_type_different_values(self):
        original = "John talked to Jane about the project."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 4, "redacted_text": "John"},
            {"entity_type": "PERSON", "start": 15, "end": 19, "redacted_text": "Jane"},
        ]
        text, tm = tokenize(original, entities, "req-001")
        assert "[PERSON_1]" in text
        assert "[PERSON_2]" in text
        assert tm.size == 2

    def test_preserves_surrounding_text(self):
        original = "Contact john@example.com for details."
        entities = [
            {"entity_type": "EMAIL_ADDRESS", "start": 8, "end": 24, "redacted_text": "john@example.com"},
        ]
        text, tm = tokenize(original, entities, "req-001")
        assert text == "Contact [EMAIL_ADDRESS_1] for details."

    def test_reuses_existing_token_map(self):
        """Passing a pre-existing token map should continue numbering."""
        tm = TokenMap(request_id="req-001")
        tm.get_or_create("PERSON", "Alice")
        assert tm.size == 1

        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 3, "redacted_text": "Bob"},
        ]
        text, tm2 = tokenize("Bob is here.", entities, "req-001", token_map=tm)
        assert "[PERSON_2]" in text
        assert tm2.size == 2
        assert tm2 is tm  # same instance

    def test_entity_value_from_text_slice(self):
        """If redacted_text is missing, use text[start:end]."""
        original = "John Smith called."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10},
        ]
        text, tm = tokenize(original, entities, "req-001")
        assert text == "[PERSON_1] called."
        assert tm.reverse_map["PERSON_1"] == "John Smith"
