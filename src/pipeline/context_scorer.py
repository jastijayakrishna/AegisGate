"""
CAPE Stage 1 — Context Risk Scoring (v2 — WSF Algorithm).

Scores each PII entity based on its surrounding semantic context.
The same entity type gets different risk scores depending on whether
it appears in a medical record, financial document, public announcement,
or generic text.

v2 Algorithm (Weighted Semantic Fingerprinting):
  1. Extract ±100-char window around each entity
  2. Compute TF-IDF weighted cosine similarity against domain vectors
  3. Apply softmax to get domain probability distribution
  4. Compute risk = domain_probability × entity_type_risk_weight
  5. Apply co-occurrence multiplier (name + SSN → higher risk for both)
  6. Require ≥2 domain signals (adversarial resistance)

v2 improvements over v1:
  - Bigrams/trigrams prevent false positives ("patient person" ≠ medical)
  - IDF weighting distinguishes specific vs common terms
  - Calibrated probability output via softmax
  - Cannot be gamed by single keyword injection

References:
  - Contextual Integrity (Nissenbaum, 2004)
  - k-anonymity quasi-identifier theory (Sweeney, 2002)
  - TF-IDF for document classification (Salton & Buckley, 1988)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from src.pipeline.domain_vectors import (
    DomainType,
    classify_domain,
)

logger = logging.getLogger("aegisgate.cape.context_scorer")

# ---------------------------------------------------------------------------
# Risk matrix: domain × entity_type → base risk score
# ---------------------------------------------------------------------------

# Default risk by entity type (when no domain matches)
_DEFAULT_ENTITY_RISK: dict[str, float] = {
    "PERSON": 0.5,
    "EMAIL_ADDRESS": 0.4,
    "PHONE_NUMBER": 0.5,
    "LOCATION": 0.3,
    "DATE_TIME": 0.2,
    "ORGANIZATION": 0.3,
    "US_SSN": 1.0,
    "CREDIT_CARD": 1.0,
    "IBAN_CODE": 1.0,
    "US_BANK_NUMBER": 1.0,
    "CRYPTO": 0.6,
    "IP_ADDRESS": 0.4,
    "US_DRIVER_LICENSE": 0.9,
    "US_PASSPORT": 0.9,
    "MEDICAL_LICENSE": 0.7,
    "URL": 0.2,
    "NRP": 0.4,  # Nationality/Religion/Political group
    "AGE": 0.3,
}

# Always-critical types — context doesn't matter
_ALWAYS_CRITICAL: frozenset[str] = frozenset({
    "US_SSN", "CREDIT_CARD", "IBAN_CODE", "US_BANK_NUMBER",
    "US_DRIVER_LICENSE", "US_PASSPORT",
})

# Domain-specific overrides (domain, entity_type) → risk
_DOMAIN_RISK_OVERRIDES: dict[tuple[DomainType, str], float] = {
    # Medical context: names and dates are highly sensitive
    ("medical", "PERSON"): 0.95,
    ("medical", "DATE_TIME"): 0.7,
    ("medical", "LOCATION"): 0.6,
    ("medical", "PHONE_NUMBER"): 0.8,
    ("medical", "EMAIL_ADDRESS"): 0.7,
    ("medical", "AGE"): 0.7,
    ("medical", "NRP"): 0.8,

    # Financial context
    ("financial", "PERSON"): 0.8,
    ("financial", "PHONE_NUMBER"): 0.7,
    ("financial", "EMAIL_ADDRESS"): 0.7,
    ("financial", "ORGANIZATION"): 0.5,
    ("financial", "LOCATION"): 0.5,
    ("financial", "DATE_TIME"): 0.5,

    # Legal context
    ("legal", "PERSON"): 0.85,
    ("legal", "DATE_TIME"): 0.6,
    ("legal", "LOCATION"): 0.6,
    ("legal", "ORGANIZATION"): 0.5,
    ("legal", "AGE"): 0.6,

    # HR context
    ("hr", "PERSON"): 0.9,
    ("hr", "PHONE_NUMBER"): 0.8,
    ("hr", "EMAIL_ADDRESS"): 0.8,
    ("hr", "DATE_TIME"): 0.6,
    ("hr", "LOCATION"): 0.5,
    ("hr", "AGE"): 0.7,

    # Public context: most entities are low risk
    ("public", "PERSON"): 0.2,
    ("public", "ORGANIZATION"): 0.1,
    ("public", "DATE_TIME"): 0.1,
    ("public", "LOCATION"): 0.1,
    ("public", "EMAIL_ADDRESS"): 0.3,
    ("public", "PHONE_NUMBER"): 0.3,
    ("public", "AGE"): 0.15,
}

# Co-occurrence groups: when these entity types appear together,
# risk escalates for ALL entities in the interaction
_HIGH_RISK_COMBOS: list[frozenset[str]] = [
    frozenset({"PERSON", "US_SSN"}),
    frozenset({"PERSON", "CREDIT_CARD"}),
    frozenset({"PERSON", "US_BANK_NUMBER"}),
    frozenset({"PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS"}),
    frozenset({"PERSON", "DATE_TIME", "LOCATION"}),
]

_CO_OCCURRENCE_BOOST = 0.2  # added to risk when a combo matches


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContextScoredEntity:
    """PII entity with context-aware risk scoring."""
    entity_type: str
    start: int
    end: int
    score: float           # original Presidio confidence
    original_text: str
    context_risk: float    # 0.0–1.0 risk based on context
    domain: DomainType     # detected semantic domain
    co_occurrence_boost: float = 0.0
    domain_confidence: float = 0.0  # v2: WSF confidence for this entity


@dataclass
class ContextScoreResult:
    """Result of context scoring for all entities in a text."""
    entities: list[ContextScoredEntity]
    dominant_domain: DomainType
    domain_scores: dict[DomainType, float]
    max_context_risk: float
    co_occurrence_triggered: bool = False


# ---------------------------------------------------------------------------
# Context Scorer v2
# ---------------------------------------------------------------------------


class ContextScorer:
    """
    Scores PII entities based on surrounding semantic context using WSF.

    v2: Uses Weighted Semantic Fingerprinting (TF-IDF bigrams/trigrams)
    instead of v1's keyword matching. Produces calibrated domain probabilities
    and requires multiple domain signals for classification (adversarial
    resistance).

    The same PERSON entity gets risk=0.95 in a medical record but
    risk=0.2 in a press release — because context determines sensitivity.
    """

    def __init__(
        self,
        window_chars: int = 200,
        co_occurrence_boost: float = _CO_OCCURRENCE_BOOST,
        min_domain_confidence: float = 0.3,
        min_domain_signals: int = 2,
    ) -> None:
        self._window_chars = window_chars
        self._co_boost = co_occurrence_boost
        self._min_confidence = min_domain_confidence
        self._min_signals = min_domain_signals

    def score(
        self,
        text: str,
        entities: list[dict],
    ) -> ContextScoreResult:
        """
        Score all PII entities with context-aware risk.

        Parameters
        ----------
        text : str
            The original (pre-redaction) text.
        entities : list[dict]
            Entity dicts with keys: entity_type, start, end, score, redacted_text.

        Returns
        -------
        ContextScoreResult
        """
        if not entities:
            return ContextScoreResult(
                entities=[], dominant_domain="generic",
                domain_scores={}, max_context_risk=0.0,
            )

        # 1. Detect global document domain using WSF
        global_domain, global_scores, global_confidence = classify_domain(
            text,
            min_confidence=self._min_confidence,
            min_signals=self._min_signals,
        )

        # 2. Detect entity types present (for co-occurrence)
        entity_types_present = frozenset(e["entity_type"] for e in entities)
        co_boost = self._compute_co_occurrence_boost(entity_types_present)
        co_triggered = co_boost > 0.0

        # 3. Score each entity
        scored: list[ContextScoredEntity] = []
        for ent in entities:
            etype = ent["entity_type"]
            start = ent["start"]
            end = ent["end"]
            original_text = ent.get("redacted_text", text[start:min(end, len(text))])

            # Per-entity local domain via WSF (may differ from global)
            window = self._extract_window(text, start, end)
            local_domain, _, local_confidence = classify_domain(
                window,
                min_confidence=self._min_confidence,
                min_signals=self._min_signals,
            )

            # Use local domain if confident, otherwise global
            if local_domain != "generic":
                domain = local_domain
                confidence = local_confidence
            else:
                domain = global_domain
                confidence = global_confidence

            # Compute base risk
            if etype in _ALWAYS_CRITICAL:
                base_risk = 1.0
            else:
                override_key = (domain, etype)
                if override_key in _DOMAIN_RISK_OVERRIDES:
                    base_risk = _DOMAIN_RISK_OVERRIDES[override_key]
                else:
                    base_risk = _DEFAULT_ENTITY_RISK.get(etype, 0.5)

            # Apply co-occurrence boost
            final_risk = min(1.0, base_risk + co_boost)

            scored.append(ContextScoredEntity(
                entity_type=etype,
                start=start,
                end=end,
                score=ent.get("score", 0.0),
                original_text=original_text,
                context_risk=round(final_risk, 4),
                domain=domain,
                co_occurrence_boost=round(co_boost, 4),
                domain_confidence=round(confidence, 4),
            ))

        max_risk = max(e.context_risk for e in scored) if scored else 0.0

        return ContextScoreResult(
            entities=scored,
            dominant_domain=global_domain,
            domain_scores=global_scores,
            max_context_risk=round(max_risk, 4),
            co_occurrence_triggered=co_triggered,
        )

    def _extract_window(self, text: str, start: int, end: int) -> str:
        """Extract ±window_chars characters around the entity."""
        win_start = max(0, start - self._window_chars)
        win_end = min(len(text), end + self._window_chars)
        return text[win_start:win_end]

    def _compute_co_occurrence_boost(self, types_present: frozenset[str]) -> float:
        """Check if entity types form a high-risk combination."""
        for combo in _HIGH_RISK_COMBOS:
            if combo.issubset(types_present):
                return self._co_boost
        return 0.0
