"""
PII Stripper — removes PII entirely from text.

Used when task analysis determines the AI doesn't need identity
information (e.g., summarization, analysis, translation).
Replaces PII with generic descriptions instead of realistic fakes.

Example:
    "John Smith, age 45, SSN 123-45-6789 needs a summary."
    → "A person needs a summary."
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Entity type → generic replacement mapping
# ---------------------------------------------------------------------------

# First occurrence vs subsequent for the same type
_GENERIC_MAP: dict[str, tuple[str, str]] = {
    "PERSON":              ("a person", "another person"),
    "EMAIL_ADDRESS":       ("[email]", "[email]"),
    "PHONE_NUMBER":        ("[phone]", "[phone]"),
    "US_SSN":              ("[REDACTED]", "[REDACTED]"),
    "CREDIT_CARD":         ("[REDACTED]", "[REDACTED]"),
    "US_BANK_NUMBER":      ("[REDACTED]", "[REDACTED]"),
    "IBAN_CODE":           ("[REDACTED]", "[REDACTED]"),
    "IP_ADDRESS":          ("[IP address]", "[IP address]"),
    "US_DRIVER_LICENSE":   ("[REDACTED]", "[REDACTED]"),
    "US_PASSPORT":         ("[REDACTED]", "[REDACTED]"),
    "LOCATION":            ("a location", "another location"),
    "ADDRESS":             ("an address", "another address"),
    "DATE_TIME":           ("a date", "another date"),
    "DATE":                ("a date", "another date"),
    "ORGANIZATION":        ("an organization", "another organization"),
    "COMPANY":             ("a company", "another company"),
    "AGE":                 ("[age removed]", "[age removed]"),
    "NRP":                 ("a country", "another country"),
    "URL":                 ("[URL]", "[URL]"),
    "CRYPTO":              ("[REDACTED]", "[REDACTED]"),
    "MEDICAL_LICENSE":     ("[REDACTED]", "[REDACTED]"),
    "API_KEY":             ("[REDACTED]", "[REDACTED]"),
    "DATABASE_CONNECTION": ("[REDACTED]", "[REDACTED]"),
    "PRIVATE_KEY":         ("[REDACTED]", "[REDACTED]"),
    "GITHUB_TOKEN":        ("[REDACTED]", "[REDACTED]"),
    "AWS_KEY":             ("[REDACTED]", "[REDACTED]"),
}

# Fallback for unknown entity types
_DEFAULT_GENERIC = ("[REDACTED]", "[REDACTED]")


@dataclass(slots=True)
class StrippedEntity:
    """Record of a stripped entity for audit trail."""
    entity_type: str
    original_value: str
    replacement: str
    start: int
    end: int


@dataclass
class StripResult:
    """Result of PII stripping."""
    text: str
    entities_stripped: list[StrippedEntity] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.entities_stripped)


class PIIStripper:
    """
    Strips PII from text by replacing with generic descriptions.

    Unlike semantic replacement which creates realistic fakes,
    stripping removes identity information entirely:
    - "John Smith" → "a person"
    - "123-45-6789" → "[REDACTED]"
    - "john@example.com" → "[email]"
    """

    def strip(
        self,
        text: str,
        entities: list[dict],
    ) -> StripResult:
        """
        Remove PII from text, replacing with generic descriptions.

        Parameters
        ----------
        text : str
            Original text containing PII.
        entities : list[dict]
            Entities with keys: entity_type, start, end, redacted_text.

        Returns
        -------
        StripResult with cleaned text and audit trail.
        """
        if not entities:
            return StripResult(text=text)

        # Track occurrences per type for first/subsequent distinction
        type_counts: dict[str, int] = {}
        stripped: list[StrippedEntity] = []

        # Sort by start position descending for safe replacement
        sorted_entities = sorted(entities, key=lambda e: e["start"], reverse=True)

        result = text
        for ent in sorted_entities:
            entity_type = ent["entity_type"]
            start = ent["start"]
            end = min(ent["end"], len(result))
            original_value = ent.get("redacted_text", result[start:end])

            # Get generic replacement
            first, subsequent = _GENERIC_MAP.get(entity_type, _DEFAULT_GENERIC)
            count = type_counts.get(entity_type, 0)
            replacement = first if count == 0 else subsequent
            type_counts[entity_type] = count + 1

            # Standard replacement
            result = result[:start] + replacement + result[end:]
            stripped.append(StrippedEntity(
                entity_type=entity_type,
                original_value=original_value,
                replacement=replacement,
                start=start,
                end=end,
            ))

        # Reverse so audit trail is in document order
        stripped.reverse()

        # Clean up double spaces and leading/trailing whitespace
        while "  " in result:
            result = result.replace("  ", " ")
        result = result.strip()

        return StripResult(text=result, entities_stripped=stripped)

