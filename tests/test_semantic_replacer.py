"""Tests for CAPE Stage 2 — Semantic Substitution."""

from __future__ import annotations

import pytest

from src.pipeline.semantic_replacer import (
    SemanticReplacer,
    SubstitutionMap,
    desubstitute,
    desubstitute_stream,
)


class TestSemanticReplacer:
    """Test Faker-based semantic substitution."""

    def setup_method(self) -> None:
        self.replacer = SemanticReplacer()

    # ------------------------------------------------------------------
    # Core substitution
    # ------------------------------------------------------------------

    def test_substitutes_person_name(self) -> None:
        """Person name should be replaced with a realistic fake name."""
        text = "Patient John Smith was admitted."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18},
        ]
        result, sub_map = self.replacer.substitute(text, entities, "req-001")

        # Original name should be gone
        assert "John Smith" not in result
        # Structure preserved
        assert result.startswith("Patient ")
        assert result.endswith(" was admitted.")
        assert sub_map.size == 1

    def test_substitutes_email(self) -> None:
        """Email should be replaced with a fake email."""
        text = "Contact john@example.com for details."
        entities = [
            {"entity_type": "EMAIL_ADDRESS", "start": 8, "end": 24},
        ]
        result, sub_map = self.replacer.substitute(text, entities, "req-002")
        assert "john@example.com" not in result
        assert "@" in result  # still looks like an email

    # ------------------------------------------------------------------
    # Deterministic behavior
    # ------------------------------------------------------------------

    def test_deterministic_same_request_id(self) -> None:
        """Same input + same request_id → same output."""
        text = "John Smith works here."
        entities = [{"entity_type": "PERSON", "start": 0, "end": 10}]

        result1, _ = self.replacer.substitute(text, entities, "req-123")
        result2, _ = self.replacer.substitute(text, entities, "req-123")
        assert result1 == result2

    def test_different_request_ids_different_output(self) -> None:
        """Different request_ids → different fakes (scope isolation)."""
        text = "John Smith works here."
        entities = [{"entity_type": "PERSON", "start": 0, "end": 10}]

        result1, _ = self.replacer.substitute(text, entities, "req-AAA")
        result2, _ = self.replacer.substitute(text, entities, "req-BBB")
        assert result1 != result2

    # ------------------------------------------------------------------
    # Deterministic reuse within request
    # ------------------------------------------------------------------

    def test_same_value_reused_in_request(self) -> None:
        """Same original value appearing twice → same fake both times."""
        text = "John Smith met John Smith at the park."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10},
            {"entity_type": "PERSON", "start": 15, "end": 25},
        ]
        result, sub_map = self.replacer.substitute(text, entities, "req-reuse")

        # Both occurrences should be the same fake
        fake = sub_map.get_fake("John Smith")
        assert fake is not None
        assert result.count(fake) == 2
        assert sub_map.size == 1  # only 1 mapping since same value

    # ------------------------------------------------------------------
    # Multiple entity types
    # ------------------------------------------------------------------

    def test_multiple_entity_types(self) -> None:
        """Multiple different entity types in one text."""
        text = "John Smith, SSN 123-45-6789, lives in New York."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10},
            {"entity_type": "US_SSN", "start": 16, "end": 27},
            {"entity_type": "LOCATION", "start": 38, "end": 46},
        ]
        result, sub_map = self.replacer.substitute(text, entities, "req-multi")

        assert "John Smith" not in result
        assert "123-45-6789" not in result
        assert "New York" not in result
        assert sub_map.size == 3

    # ------------------------------------------------------------------
    # Empty / edge cases
    # ------------------------------------------------------------------

    def test_empty_entities(self) -> None:
        """No entities → text unchanged."""
        text = "Nothing to see here."
        result, sub_map = self.replacer.substitute(text, [], "req-empty")
        assert result == text
        assert sub_map.size == 0

    def test_entity_at_start(self) -> None:
        """Entity at position 0."""
        text = "John works."
        entities = [{"entity_type": "PERSON", "start": 0, "end": 4}]
        result, sub_map = self.replacer.substitute(text, entities, "req-start")
        assert "John" not in result
        assert result.endswith(" works.")

    def test_entity_at_end(self) -> None:
        """Entity at the end of text."""
        text = "Call 555-1234"
        entities = [{"entity_type": "PHONE_NUMBER", "start": 5, "end": 13}]
        result, sub_map = self.replacer.substitute(text, entities, "req-end")
        assert "555-1234" not in result


class TestSubstitutionMap:
    """Test bidirectional mapping."""

    def test_add_and_lookup(self) -> None:
        sub_map = SubstitutionMap(request_id="test")
        sub_map.add("John Smith", "Michael Davis", "PERSON")

        assert sub_map.get_fake("John Smith") == "Michael Davis"
        assert sub_map.get_original("Michael Davis") == "John Smith"
        assert sub_map.size == 1

    def test_missing_lookup_returns_none(self) -> None:
        sub_map = SubstitutionMap()
        assert sub_map.get_fake("nonexistent") is None
        assert sub_map.get_original("nonexistent") is None


class TestDesubstitute:
    """Test reverse substitution."""

    def test_desubstitute_restores_original(self) -> None:
        """Round-trip: substitute → desubstitute = original."""
        replacer = SemanticReplacer()
        original = "Patient John Smith was diagnosed."
        entities = [{"entity_type": "PERSON", "start": 8, "end": 18}]

        substituted, sub_map = replacer.substitute(original, entities, "req-round")
        restored = desubstitute(substituted, sub_map)

        assert restored == original

    def test_desubstitute_empty_map(self) -> None:
        """Empty sub_map → text unchanged."""
        text = "Nothing changed."
        result = desubstitute(text, SubstitutionMap())
        assert result == text

    def test_desubstitute_multiple_values(self) -> None:
        """Multiple substitutions reversed correctly."""
        replacer = SemanticReplacer()
        original = "John Smith emailed jane@test.com about the project."
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10},
            {"entity_type": "EMAIL_ADDRESS", "start": 19, "end": 32},
        ]

        substituted, sub_map = replacer.substitute(original, entities, "req-multi-desub")
        restored = desubstitute(substituted, sub_map)
        assert restored == original


class TestDesubstituteStream:
    """Test streaming desubstitution."""

    def test_full_chunk_desubstituted(self) -> None:
        """Complete fake value in one chunk."""
        sub_map = SubstitutionMap()
        sub_map.add("John", "Mike", "PERSON")

        output, buffer = desubstitute_stream("Hello Mike, how are you?", sub_map)
        # Some text may be in buffer due to lookahead
        full_result = output + desubstitute(buffer, sub_map)
        assert "John" in full_result

    def test_empty_map_passthrough(self) -> None:
        """Empty map → passthrough."""
        output, buffer = desubstitute_stream("hello", SubstitutionMap())
        assert output == "hello"
        assert buffer == ""
