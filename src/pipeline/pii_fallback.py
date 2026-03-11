"""
Lightweight regex-based PII detector for demo mode.

Works out of the box without presidio_analyzer or spaCy models.
Detects common PII patterns: names, SSN, email, phone, credit cards,
IP addresses, dates, and ages.

Returns the same entity dict format as the full PIIScanner so the
rest of the CAPE pipeline works unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Entity patterns  (ORDER MATTERS: more-specific patterns first)
# ---------------------------------------------------------------------------

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # US Social Security Number (123-45-6789)
    ("US_SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # Canadian SIN (123 456 789 or 123-456-789)
    ("US_SSN", re.compile(r"\b\d{3}[- ]\d{3}[- ]\d{3}\b")),
    # UK National Insurance Number (AB 12 34 56 C)
    ("US_SSN", re.compile(r"\b[A-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-Z]\b")),
    # Context-triggered ID numbers: "sin/ssn/national id/tax id ... <number>"
    # The captured value must contain at least one digit (prevents backtrack
    # false positives like capturing the word "number").
    ("US_SSN", re.compile(
        r"(?i)(?:sin\s*(?:number|no\.?|#)?|ssn\s*(?:number|no\.?|#)?|"
        r"social\s+(?:security|insurance)\s*(?:number|no\.?|#)?|"
        r"national\s+id(?:entity)?\s*(?:number|no\.?|#)?|"
        r"tax\s+id\s*(?:number|no\.?|#)?|"
        r"passport\s*(?:number|no\.?|#)?|"
        r"driver'?s?\s+licen[sc]e\s*(?:number|no\.?|#)?|"
        r"licen[sc]e\s*(?:number|no\.?|#)?|"
        r"employee\s+id\s*(?:number|no\.?|#)?|"
        r"patient\s+id\s*(?:number|no\.?|#)?|"
        r"account\s*(?:number|no\.?|#)?|"
        r"member\s*(?:number|no\.?|#)?|"
        r"mrn\s*(?:number|no\.?|#)?|"
        r"medical\s+record\s*(?:number|no\.?|#)?|"
        r"policy\s*(?:number|no\.?|#)?|"
        r"case\s*(?:number|no\.?|#)?|"
        r"claim\s*(?:number|no\.?|#)?|"
        r"invoice\s*(?:number|no\.?|#)?|"
        r"order\s*(?:number|no\.?|#)?|"
        r"reference\s*(?:number|no\.?|#)?)"
        r"\s*(?:is|:|=|\s)\s*"
        r"(\b(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9][A-Za-z0-9\-]{3,18}[A-Za-z0-9]\b)"
    )),
    # Database connection strings (BEFORE email — connection strings contain @
    # which would otherwise match as email)
    ("DATABASE_CONNECTION", re.compile(
        r"(?i)(?:mysql|postgres(?:ql)?|mongodb(?:\+srv)?|redis|sqlite|"
        r"mariadb|mssql|oracle)"
        r"(?:\+[a-z0-9]+)?://[^\s]+"
    )),
    # Email
    ("EMAIL_ADDRESS", re.compile(
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
    )),
    # IBAN (before phone/CC — long digit sequences would otherwise be
    # consumed by shorter patterns)
    ("IBAN_CODE", re.compile(
        r"\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}(?:[A-Z0-9]?){0,16}\b"
    )),
    # Credit card: 16 digits (before phone — 16 digits > 10 digits)
    ("CREDIT_CARD", re.compile(
        r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b"
    )),
    # IP address (only valid octets 0-255)
    ("IP_ADDRESS", re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
    )),
    # Phone (US formats with dashes, spaces, dots, or no separators;
    # also international with +CC prefix). AFTER CC/IBAN since phone
    # matches 10 digits which is a subset of 16-digit CC numbers.
    ("PHONE_NUMBER", re.compile(
        r"(?:\+\d{1,3}[- ]?)?\(?\d{3}\)?[- .]?\d{3}[- .]?\d{4}\b"
    )),
    # US Driver's License (common formats)
    ("US_DRIVER_LICENSE", re.compile(
        r"\b[A-Z]\d{3}[- ]?\d{3}[- ]?\d{2}[- ]?\d{4}\b"
    )),
    # Dates: MM/DD/YYYY, DD/MM/YYYY, YYYY-MM-DD, DD.MM.YYYY,
    #         Month DD YYYY, DD Month YYYY
    ("DATE_TIME", re.compile(
        r"\b(?:"
        r"\d{1,2}/\d{1,2}/\d{2,4}"           # slash format
        r"|\d{4}-\d{2}-\d{2}"                  # ISO format
        r"|\d{1,2}\.\d{1,2}\.\d{2,4}"         # European dot format
        r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"[a-z]*\.?\s+\d{1,2},?\s+\d{4}"      # Month DD, YYYY
        r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"[a-z]*\.?,?\s+\d{4}"                 # DD Month YYYY
        r")\b",
        re.IGNORECASE,
    )),
    # Age patterns
    ("AGE", re.compile(r"\b(\d{1,3})[- ]?years?[- ]?old\b", re.IGNORECASE)),
    ("AGE", re.compile(r"\bage[d]?\s+(\d{1,3})\b", re.IGNORECASE)),
    # API keys / secrets (key=value, key: value, or JSON "key": "value")
    ("API_KEY", re.compile(
        r"(?i)(?:api[_\-]?key|secret(?:[_\-]?(?:key|access[_\-]?key))?|"
        r"password|token|credential|"
        r"aws[_\-]?(?:secret[_\-]?)?(?:access[_\-]?)?key|"
        r"private[_\-]?key|auth(?:orization)?)"
        r"['\"]?"                               # optional closing quote (JSON)
        r"\s*[:=]\s*['\"]?\s*"
        r"([A-Za-z0-9\-_.+/]{8,})"
        r"['\"]?"
    )),
    # Bearer tokens in Authorization headers
    ("API_KEY", re.compile(
        r"(?i)(?:bearer|basic)\s+([A-Za-z0-9\-_.+/=]{8,})"
    )),
    # Private key blocks
    ("API_KEY", re.compile(
        r"-----BEGIN\s+(?:RSA\s+)?(?:PRIVATE|PUBLIC)\s+KEY-----"
    )),
]

# Name detection: capitalized word pairs that are likely names
# Excludes common non-name capitalized pairs
_COMMON_NON_NAMES: frozenset[str] = frozenset({
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
    "is", "was", "are", "were", "be", "been", "being", "has", "have", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "shall", "can", "not", "no", "yes", "it", "its", "this", "that", "these",
    "those", "he", "she", "we", "they", "i", "you", "me", "him", "her", "us",
    "them", "my", "our", "your", "his", "their", "what", "which", "who",
    "whom", "where", "when", "how", "why", "if", "then", "than", "but",
    "so", "as", "with", "from", "by", "about", "into", "through",
    "type", "new", "old", "first", "last", "next", "each", "every",
    "all", "both", "few", "more", "most", "other", "some", "such",
    "review", "analyze", "summarize", "translate", "write", "create",
    "patient", "client", "customer", "employee", "mr", "mrs", "ms", "dr",
    "dear", "hello", "hi", "regards", "sincerely",
    # Common sentence starters
    "our", "please", "help", "thank", "thanks",
    # Domain words that start with capitals in context
    "senior", "junior", "chief", "vice", "president", "director",
    "manager", "engineer", "developer", "analyst", "consultant",
    "executive", "officer",
    # Common verbs that appear capitalized at start of sentence
    "contact", "meet", "call", "send", "use",
})

# Title prefixes that precede names
_NAME_PREFIXES: tuple[str, ...] = (
    "mr.", "mrs.", "ms.", "dr.", "prof.", "mr ", "mrs ", "ms ", "dr ",
    "prof ", "patient ", "client ", "employee ", "ceo ", "cto ", "cfo ",
)

# Standard name pattern: capitalized words like "John Smith"
_NAME_PATTERN = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b"
)

# ALL-CAPS name pattern: "JOHN SMITH" (2-3 ALL-CAPS words of 2+ chars)
_ALLCAPS_NAME_PATTERN = re.compile(
    r"\b([A-Z]{2,}(?:\s+[A-Z]{2,}){1,2})\b"
)

# Common all-caps non-names to filter out
_ALLCAPS_NON_NAMES: frozenset[str] = frozenset({
    "API KEY", "AWS ACCESS", "SSH KEY", "SSL CERT", "HTTP GET",
    "HTTP POST", "IP ADDRESS", "EU US", "UK NIN", "ID NUMBER",
    "THE END", "NOT FOUND", "NO MATCH", "TO DO", "READ ONLY",
    "FOR SALE", "AT RISK", "ON HOLD",
})


@dataclass(slots=True)
class FallbackEntity:
    """A detected PII entity from regex fallback."""
    entity_type: str
    start: int
    end: int
    score: float
    redacted_text: str


class PIIFallbackDetector:
    """
    Regex-based PII detector for demo/fallback use.

    No external dependencies required. Returns entities in the same
    format expected by the CAPE pipeline.
    """

    def detect(self, text: str) -> list[dict[str, Any]]:
        """
        Detect PII entities in text using regex patterns.

        Returns list of entity dicts with keys:
        entity_type, start, end, score, redacted_text
        """
        if not text or not text.strip():
            return []

        entities: list[dict[str, Any]] = []
        used_spans: list[tuple[int, int]] = []

        # 1. Run all regex patterns
        for entity_type, pattern in _PATTERNS:
            for match in pattern.finditer(text):
                # If the pattern has capturing groups, use the last group
                # as the entity value (e.g., "sin number is 789456999" ->
                # the entity is "789456999", not the full match).
                if match.lastindex and match.lastindex >= 1:
                    start = match.start(match.lastindex)
                    end = match.end(match.lastindex)
                    value = match.group(match.lastindex)
                else:
                    start, end = match.start(), match.end()
                    value = match.group(0)

                # Skip if overlapping with existing entity
                if self._overlaps(start, end, used_spans):
                    continue

                entities.append({
                    "entity_type": entity_type,
                    "start": start,
                    "end": end,
                    "score": 0.85,
                    "redacted_text": value,
                })
                used_spans.append((start, end))

        # 2. Detect names (capitalized word pairs + ALL CAPS)
        name_entities = self._detect_names(text, used_spans)
        entities.extend(name_entities)

        # Sort by start position
        entities.sort(key=lambda e: e["start"])
        return entities

    def _detect_names(
        self, text: str, used_spans: list[tuple[int, int]]
    ) -> list[dict[str, Any]]:
        """Detect person names as capitalized word sequences."""
        results: list[dict[str, Any]] = []
        text_lower = text.lower()

        # Standard Title Case names: "John Smith"
        for match in _NAME_PATTERN.finditer(text):
            start, end = match.start(), match.end()
            value = match.group(0)
            words = value.split()

            # Trim common words from the leading/trailing edges
            # e.g., "Patient John Smith" -> "John Smith"
            while words and words[0].lower() in _COMMON_NON_NAMES:
                trimmed = words.pop(0)
                start += len(trimmed)
                # Skip whitespace after trimmed word
                while start < end and text[start] == " ":
                    start += 1

            while words and words[-1].lower() in _COMMON_NON_NAMES:
                trimmed = words.pop()
                end -= len(trimmed)
                # Skip whitespace before trimmed word
                while end > start and text[end - 1] == " ":
                    end -= 1

            # Need at least 2 words for a name
            if len(words) < 2:
                continue

            value = " ".join(words)

            # Skip single-character words
            if any(len(w) < 2 for w in words):
                continue

            # Skip if overlapping with existing entity
            if self._overlaps(start, end, used_spans):
                continue

            # Boost confidence if preceded by a name prefix
            prefix_region = text_lower[max(0, start - 15):start].strip()
            score = 0.7
            if any(prefix_region.endswith(p.strip()) for p in _NAME_PREFIXES):
                score = 0.9

            results.append({
                "entity_type": "PERSON",
                "start": start,
                "end": end,
                "score": score,
                "redacted_text": value,
            })
            used_spans.append((start, end))

        # ALL-CAPS names: "JOHN SMITH"
        for match in _ALLCAPS_NAME_PATTERN.finditer(text):
            start, end = match.start(), match.end()
            value = match.group(0)

            # Filter out common all-caps non-names
            if value in _ALLCAPS_NON_NAMES:
                continue

            words = value.split()

            # Filter words that are common non-name words
            filtered = [w for w in words if w.lower() not in _COMMON_NON_NAMES]
            if len(filtered) < 2:
                continue

            # Skip if overlapping with existing entity
            if self._overlaps(start, end, used_spans):
                continue

            results.append({
                "entity_type": "PERSON",
                "start": start,
                "end": end,
                "score": 0.6,
                "redacted_text": value,
            })
            used_spans.append((start, end))

        return results

    @staticmethod
    def _overlaps(
        start: int, end: int, spans: list[tuple[int, int]]
    ) -> bool:
        """Check if span overlaps with any existing span."""
        for s, e in spans:
            if start < e and end > s:
                return True
        return False
