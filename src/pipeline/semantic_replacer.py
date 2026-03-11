"""
CAPE Stage 2 — Collision-Safe Semantic Substitution (v2).

Replaces PII with realistic fake values instead of dead tokens.
"John Smith" → "Michael Davis" (not "[PERSON_1]")

v2 improvements over v1:
  - Per-entity seeding (no global Faker.seed() race condition)
  - Collision-proof: guarantees fake ≠ any original PII in the request
  - Aho-Corasick desubstitution: O(n) single-pass, no substring corruption
  - Streaming-safe: handles any chunk boundary via AC streamer

Key properties:
  - Deterministic: same input + same request_id → same fake output
  - Scope-isolated: different request_ids → different fakes
  - Type-preserving: person names → person names, dates → dates
  - Collision-proof: fake values guaranteed unique from originals
  - Bidirectional: can reverse the substitution on response
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

from faker import Faker

from src.pipeline.aho_corasick import AhoCorasick, AhoCorasickStreamer

logger = logging.getLogger("aegisgate.cape.semantic_replacer")

# Maximum collision retry attempts before falling back to UUID-style
_MAX_COLLISION_RETRIES = 10

# ---------------------------------------------------------------------------
# Substitution map (bidirectional: original ↔ fake)
# ---------------------------------------------------------------------------


@dataclass
class SubstitutionMap:
    """
    Bidirectional mapping between original PII values and their fake replacements.
    Used for both substitution (request) and de-substitution (response).
    """

    request_id: str = ""
    _original_to_fake: dict[str, str] = field(default_factory=dict)
    _fake_to_original: dict[str, str] = field(default_factory=dict)
    _entity_types: dict[str, str] = field(default_factory=dict)  # original → type

    def add(self, original: str, fake: str, entity_type: str = "") -> None:
        """Register an original → fake mapping."""
        self._original_to_fake[original] = fake
        self._fake_to_original[fake] = original
        if entity_type:
            self._entity_types[original] = entity_type

    def get_fake(self, original: str) -> str | None:
        """Look up the fake replacement for an original value."""
        return self._original_to_fake.get(original)

    def get_original(self, fake: str) -> str | None:
        """Look up the original value for a fake replacement."""
        return self._fake_to_original.get(fake)

    @property
    def size(self) -> int:
        return len(self._original_to_fake)

    @property
    def mappings(self) -> dict[str, str]:
        """Return a copy of original → fake mappings."""
        return dict(self._original_to_fake)

    @property
    def reverse_mappings(self) -> dict[str, str]:
        """Return fake → original mappings."""
        return dict(self._fake_to_original)

    def build_desubstitution_automaton(self) -> AhoCorasick:
        """Build an Aho-Corasick automaton for O(n) desubstitution."""
        return AhoCorasick(self._fake_to_original)

    def build_desubstitution_streamer(self) -> AhoCorasickStreamer:
        """Build a streaming desubstitution engine."""
        return AhoCorasickStreamer(self.build_desubstitution_automaton())


# ---------------------------------------------------------------------------
# Entity type → Faker method mapping
# ---------------------------------------------------------------------------

def _generate_fake(
    fake: Faker,
    entity_type: str,
    original_value: str,
) -> str:
    """Generate a type-appropriate fake value."""
    generators: dict[str, Any] = {
        "PERSON": lambda: fake.name(),
        "EMAIL_ADDRESS": lambda: fake.email(),
        "PHONE_NUMBER": lambda: fake.phone_number(),
        "LOCATION": lambda: fake.city(),
        "ADDRESS": lambda: fake.street_address(),
        "DATE_TIME": lambda: fake.date(),
        "DATE": lambda: fake.date(),
        "ORGANIZATION": lambda: fake.company(),
        "COMPANY": lambda: fake.company(),
        "US_SSN": lambda: fake.ssn(),
        "CREDIT_CARD": lambda: fake.credit_card_number(),
        "IBAN_CODE": lambda: f"GB{fake.random_int(10, 99)}{fake.lexify('????').upper()}{fake.numerify('##############')}",
        "US_BANK_NUMBER": lambda: fake.numerify("########"),
        "IP_ADDRESS": lambda: fake.ipv4(),
        "URL": lambda: fake.url(),
        "US_DRIVER_LICENSE": lambda: fake.bothify("?##-###-##-####").upper(),
        "US_PASSPORT": lambda: fake.bothify("?########").upper(),
        "NRP": lambda: fake.country(),
        "AGE": lambda: str(fake.random_int(18, 85)),
        "CRYPTO": lambda: fake.sha256()[:42],
        "MEDICAL_LICENSE": lambda: fake.bothify("ML-######").upper(),
    }

    gen = generators.get(entity_type)
    if gen:
        return gen()

    # Fallback: for unknown types, generate a plausible-looking ID
    return fake.lexify(f"?{'?' * min(len(original_value), 12)}")


def _make_entity_seed(request_id: str, entity_index: int) -> int:
    """
    Create a deterministic 128-bit seed unique to this (request, entity) pair.

    Uses full SHA256 entropy, not truncated. Per-entity seeding avoids
    global Faker.seed() race conditions in async contexts.
    """
    raw = f"{request_id}::{entity_index}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return int(digest[:32], 16)  # 128 bits of entropy


# ---------------------------------------------------------------------------
# Semantic Replacer v2
# ---------------------------------------------------------------------------


class SemanticReplacer:
    """
    Replaces PII entities with semantically equivalent fake values.

    v2: Collision-proof, per-entity deterministic seeding, no global state.
    """

    def substitute(
        self,
        text: str,
        entities: list[dict],
        request_id: str,
    ) -> tuple[str, SubstitutionMap]:
        """
        Replace PII entities in text with realistic fakes.

        Guarantees:
        - Deterministic: same (request_id, entities) → same output
        - Collision-proof: no fake value equals any original PII in this request
        - No global state mutation: safe for concurrent async use

        Parameters
        ----------
        text : str
            Original text containing PII.
        entities : list[dict]
            Entities with keys: entity_type, start, end.
        request_id : str
            Used to seed the RNG for deterministic output.

        Returns
        -------
        (substituted_text, SubstitutionMap)
        """
        if not entities:
            return text, SubstitutionMap(request_id=request_id)

        sub_map = SubstitutionMap(request_id=request_id)

        # Collect all original PII values for collision checking
        all_originals: set[str] = set()
        for ent in entities:
            start = ent["start"]
            end = min(ent["end"], len(text))
            all_originals.add(text[start:end])

        # Sort entities by start position (descending) for safe text replacement
        sorted_entities = sorted(entities, key=lambda e: e["start"], reverse=True)

        result = text
        for idx, ent in enumerate(sorted_entities):
            start = ent["start"]
            end = min(ent["end"], len(text))
            entity_type = ent["entity_type"]
            original = text[start:end]

            # Deterministic reuse: same original value → same fake
            existing = sub_map.get_fake(original)
            if existing:
                replacement = existing
            else:
                replacement = self._generate_collision_free(
                    request_id=request_id,
                    entity_index=idx,
                    entity_type=entity_type,
                    original_value=original,
                    all_originals=all_originals,
                    existing_fakes=set(sub_map.mappings.values()),
                )
                sub_map.add(original, replacement, entity_type)

            result = result[:start] + replacement + result[end:]

        logger.debug(
            "Substituted %d entities in request %s (collision-proof)",
            sub_map.size, request_id,
        )

        return result, sub_map

    @staticmethod
    def _generate_collision_free(
        request_id: str,
        entity_index: int,
        entity_type: str,
        original_value: str,
        all_originals: set[str],
        existing_fakes: set[str],
    ) -> str:
        """
        Generate a fake value guaranteed not to collide with any original PII
        or any previously generated fake in this request.
        """
        for attempt in range(_MAX_COLLISION_RETRIES):
            # Per-entity, per-attempt deterministic seed
            seed = _make_entity_seed(request_id, entity_index * 100 + attempt)
            fake = Faker()
            fake.seed_instance(seed)

            candidate = _generate_fake(fake, entity_type, original_value)

            # Check for collisions
            if candidate not in all_originals and candidate not in existing_fakes:
                return candidate

            logger.debug(
                "Collision detected for entity %d attempt %d: %r → %r",
                entity_index, attempt, original_value[:20], candidate[:20],
            )

        # Fallback: UUID-style guaranteed unique (extremely rare path)
        fallback_hash = hashlib.sha256(
            f"{request_id}::fallback::{entity_index}".encode()
        ).hexdigest()[:12]
        fallback = f"Entity_{fallback_hash}"
        logger.warning(
            "Exhausted collision retries for entity %d, using fallback: %s",
            entity_index, fallback,
        )
        return fallback


def desubstitute(text: str, sub_map: SubstitutionMap) -> str:
    """
    Reverse a semantic substitution: replace fake values with originals.

    Uses Aho-Corasick automaton for O(n) single-pass replacement with
    longest-match semantics. No substring corruption possible.
    """
    if sub_map.size == 0:
        return text

    ac = sub_map.build_desubstitution_automaton()
    return ac.replace(text)


def desubstitute_stream(
    chunk: str,
    sub_map: SubstitutionMap,
    buffer: str = "",
) -> tuple[str, str]:
    """
    Streaming-safe desubstitution with lookahead buffer.

    Returns (output_text, remaining_buffer).
    If a fake value might be split across chunks, it's held in buffer.

    Note: For optimal streaming performance, prefer using
    SubstitutionMap.build_desubstitution_streamer() which maintains
    state across calls without rebuilding the automaton.
    """
    if sub_map.size == 0:
        return buffer + chunk, ""

    combined = buffer + chunk

    # Find the longest fake value to determine buffer size
    max_fake_len = max(len(f) for f in sub_map.reverse_mappings.keys())

    # Keep enough buffer for a potentially split fake value
    safe_boundary = max(0, len(combined) - max_fake_len)

    # Replace in the safe portion using Aho-Corasick
    safe_text = combined[:safe_boundary] if safe_boundary > 0 else ""
    new_buffer = combined[safe_boundary:]

    if safe_text:
        ac = sub_map.build_desubstitution_automaton()
        safe_text = ac.replace(safe_text)

    return safe_text, new_buffer
