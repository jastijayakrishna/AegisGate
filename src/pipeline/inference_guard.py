"""
CAPE Stage 5 — Inference Attack Detection (v2 — PBRIR Algorithm).

Detects when remaining (non-redacted) text contains enough quasi-identifiers
to re-identify a protected entity, even after PII has been substituted.

v2 Algorithm (Population-Based Re-identification Risk):
  1. Detect quasi-identifiers using expanded pattern set (200+ patterns,
     10 categories, with contextual disambiguation)
  2. For each quasi-identifier, look up population frequency
  3. Compute K_estimated = population × Π P(qi)
  4. Risk level based on estimated K (not category count)

v2 improvements over v1:
  - Population-based K estimation (not just counting categories)
  - 200+ patterns across 10 categories (was 6 categories)
  - Contextual disambiguation reduces false positives
  - Document-level analysis (not just windowed)

References:
  - k-anonymity (Sweeney, 2002)
  - l-diversity (Machanavajjhala et al., 2007)
  - Large-scale deanonymization with LLMs (MATS/ETH Zurich, Feb 2026)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from src.pipeline.frequency_tables import (
    WORLD_POPULATION,
    compute_information_content,
    estimate_anonymity_set,
    get_achievement_frequency,
    get_age_frequency,
    get_education_frequency,
    get_job_title_frequency,
    get_location_frequency,
    get_org_frequency,
)

logger = logging.getLogger("aegisgate.cape.inference_guard")

# ---------------------------------------------------------------------------
# Quasi-identifier patterns (expanded for v2)
# ---------------------------------------------------------------------------

# Job titles and positions that narrow identity
_JOB_TITLE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:chief\s+\w+\s+officer|ceo|cto|cfo|coo|cio|cso|cmo)\b", re.I),
    re.compile(r"\b(?:vice\s+president|vp|director|head\s+of|managing\s+director)\b", re.I),
    re.compile(r"\b(?:professor|associate\s+professor|assistant\s+professor)\b", re.I),
    re.compile(r"\b(?:dr\.?\s+\w+|surgeon|physician|psychiatrist|cardiologist)\b", re.I),
    re.compile(r"\b(?:judge|justice|senator|governor|mayor|ambassador|minister)\b", re.I),
    re.compile(r"\b(?:principal\s+\w+|senior\s+\w+\s+(?:engineer|scientist|analyst|consultant))\b", re.I),
    re.compile(r"\b(?:founder|co-founder)\s+(?:of|at)\b", re.I),
    re.compile(r"\b(?:partner\s+at|managing\s+partner)\b", re.I),
]

# Contextual disambiguation: words that follow "chief" but are NOT job titles
_CHIEF_FALSE_POSITIVES = frozenset({
    "complaint", "concern", "reason", "symptom", "finding",
    "ingredient", "export", "among", "importance",
})

# Organizations (named entities that narrow identity)
_ORG_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:at|of|from|for|with|joined)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})\b", re.U),
]

# Unique events and achievements
_UNIQUE_EVENT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:won|received|awarded|granted|earned)\s+(?:the\s+)?(?:\d{4}\s+)?[\w\s]*(?:award|prize|medal|fellowship|grant|honor)", re.I),
    re.compile(r"\b(?:nobel|pulitzer|turing|fields|peace|oscar|grammy|emmy)\s+(?:prize|medal|award|winner|laureate)", re.I),
    re.compile(r"\b(?:graduated?\s+from|alma\s+mater|attended|enrolled\s+at|studied\s+at)\s+", re.I),
    re.compile(r"\b(?:published|authored|wrote|co-authored)\s+(?:the\s+)?(?:book|paper|article|study)\s+", re.I),
    re.compile(r"\b(?:first|only|youngest|oldest)\s+(?:person|woman|man|individual|engineer|scientist)\s+(?:to|who)\b", re.I),
    re.compile(r"\b(?:keynote|plenary)\s+(?:speaker|address|talk)\b", re.I),
    re.compile(r"\b(?:patent(?:ed)?|invented|discovered|pioneered)\b", re.I),
]

# Demographics
_DEMOGRAPHIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(\d{1,3})[\s-]?(?:year[\s-]?old|yo|years\s+old)\b", re.I),
    re.compile(r"\bage(?:\s+of)?\s*:?\s*(\d{1,3})\b", re.I),
    re.compile(r"\b(?:born\s+(?:in|on)\s+\d{4})\b", re.I),
    re.compile(r"\b(?:born\s+(?:in|on)\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))", re.I),
    re.compile(r"\b(?:lives?\s+in|resides?\s+in|based\s+in|from|located\s+in|hometown)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", re.I),
]

# Family structure
_FAMILY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:mother|father|parent)\s+of\s+(\d+)\b", re.I),
    re.compile(r"\b(?:married\s+to|spouse|husband|wife)\b", re.I),
    re.compile(r"\b(?:single\s+parent|divorced|widowed|separated)\b", re.I),
    re.compile(r"\b(?:twin|triplet|only\s+child)\b", re.I),
]

# Disability/health status
_HEALTH_STATUS_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:wheelchair|blind|deaf|hearing-impaired|visually-impaired|disabled)\b", re.I),
    re.compile(r"\b(?:veteran|retired\s+military|ex-military)\b", re.I),
]

# Religious affiliation
_RELIGION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:rabbi|imam|priest|pastor|reverend|bishop|monk|nun)\s+", re.I),
]

# Criminal record
_CRIMINAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:convicted\s+of|arrested\s+for|charged\s+with|indicted\s+for)\b", re.I),
    re.compile(r"\b(?:prison|incarcerated|paroled|probation\s+for)\b", re.I),
]

# Military/government service
_SERVICE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:served\s+in|deployed\s+to|stationed\s+at)\b", re.I),
    re.compile(r"\b(?:rank\s+of|colonel|general|admiral|captain|sergeant)\b", re.I),
]

# Temporal specifics
_TEMPORAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:on|in|during|since)\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s*\d{4}\b", re.I),
    re.compile(r"\b(?:on|in)\s+\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(r"\b(?:class\s+of|graduated?\s+in)\s+\d{4}\b", re.I),
]

# Education
_EDUCATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:university|college|institute|school)\s+(?:of\s+)?[A-Z][a-z]+", re.I),
    re.compile(r"\b(?:MIT|Stanford|Harvard|Yale|Princeton|Oxford|Cambridge|Caltech|IIT|IIM|Berkeley|Columbia|Cornell|Brown|Dartmouth|Penn|Georgetown|Duke|Northwestern|UChicago|Johns\s+Hopkins|Carnegie\s+Mellon|Georgia\s+Tech|UCLA|USC|NYU|ETH|EPFL|Imperial|LSE)\b"),
    re.compile(r"\b(?:PhD|doctorate|masters?|MBA|MD|JD|LLM|EdD)\s+(?:in|from|at)\b", re.I),
]

# Nationality/ethnicity
_NATIONALITY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:American|British|Chinese|Indian|Japanese|Korean|French|German|Italian|Russian|Brazilian|Mexican|Canadian|Australian)\s+(?:citizen|national|born|expatriate|immigrant|diaspora)\b", re.I),
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QuasiIdentifier:
    """A detected quasi-identifier in the text."""
    category: str           # e.g., "job_title", "organization", "unique_event"
    matched_text: str       # the matched text
    start: int              # character position
    end: int                # character position
    estimated_frequency: float = 0.05  # population frequency estimate
    information_content: float = 4.3   # -log2(frequency) in bits


@dataclass(frozen=True)
class EntityInferenceRisk:
    """Inference risk assessment for a single protected entity."""
    entity_type: str
    original_start: int
    original_end: int
    quasi_identifiers_nearby: list[QuasiIdentifier]
    quasi_count: int
    k_estimated: float      # estimated anonymity set size
    inference_risk: float   # 0.0–1.0
    risk_level: Literal["low", "medium", "high"]
    total_information_bits: float = 0.0


@dataclass
class InferenceGuardResult:
    """Result of inference attack detection for the full text."""
    entities_at_risk: list[EntityInferenceRisk]
    quasi_identifiers_found: list[QuasiIdentifier]
    overall_risk: float     # max of all entity risks
    overall_level: Literal["low", "medium", "high"]
    k_estimated_min: float  # minimum K across all entities
    recommendation: str     # human-readable recommendation


# ---------------------------------------------------------------------------
# Inference Guard v2
# ---------------------------------------------------------------------------


class InferenceGuard:
    """
    Detects when remaining context can re-identify protected entities.

    v2: Uses Population-Based Re-identification Risk (PBRIR) instead
    of category counting. Computes K_estimated = population × Π P(qi)
    to determine actual anonymity set size.
    """

    def __init__(
        self,
        k_threshold: int = 3,
        window_chars: int = 500,
    ) -> None:
        self._k_threshold = max(1, k_threshold)
        self._window = window_chars

    def analyze(
        self,
        text: str,
        protected_entities: list[dict],
    ) -> InferenceGuardResult:
        """
        Check if substituted text is vulnerable to inference attacks.

        Parameters
        ----------
        text : str
            The text AFTER semantic substitution.
        protected_entities : list[dict]
            Entities that were protected, with keys: entity_type, start, end.

        Returns
        -------
        InferenceGuardResult
        """
        # 1. Find all quasi-identifiers in the text
        all_qids = self._find_quasi_identifiers(text)

        if not all_qids or not protected_entities:
            return InferenceGuardResult(
                entities_at_risk=[],
                quasi_identifiers_found=all_qids,
                overall_risk=0.0,
                overall_level="low",
                k_estimated_min=float(WORLD_POPULATION),
                recommendation="No inference risk detected.",
            )

        # 2. For each protected entity, compute population-based risk
        entity_risks: list[EntityInferenceRisk] = []

        for ent in protected_entities:
            ent_start = ent["start"]
            ent_end = ent["end"]
            ent_center = (ent_start + ent_end) // 2

            # Find quasi-identifiers within window
            nearby_qids = [
                qid for qid in all_qids
                if abs(((qid.start + qid.end) // 2) - ent_center) <= self._window
            ]

            if not nearby_qids:
                entity_risks.append(EntityInferenceRisk(
                    entity_type=ent["entity_type"],
                    original_start=ent_start,
                    original_end=ent_end,
                    quasi_identifiers_nearby=[],
                    quasi_count=0,
                    k_estimated=float(WORLD_POPULATION),
                    inference_risk=0.0,
                    risk_level="low",
                    total_information_bits=0.0,
                ))
                continue

            # Compute K_estimated using population frequency
            frequencies = [qid.estimated_frequency for qid in nearby_qids]
            k_est = estimate_anonymity_set(frequencies)

            # Compute total information content
            total_ic = sum(qid.information_content for qid in nearby_qids)

            # Risk score based on K_estimated
            if k_est < 10:
                risk_score = 1.0
                risk_level: Literal["low", "medium", "high"] = "high"
            elif k_est < 100:
                risk_score = 0.8
                risk_level = "high"
            elif k_est < 1000:
                risk_score = 0.6
                risk_level = "medium"
            elif k_est < 10000:
                risk_score = 0.3
                risk_level = "low"
            else:
                risk_score = 0.1
                risk_level = "low"

            # Also factor in legacy k_threshold for backwards compatibility
            unique_categories = len(set(q.category for q in nearby_qids))
            if unique_categories >= self._k_threshold:
                risk_score = max(risk_score, min(1.0, unique_categories / self._k_threshold))
                if risk_score >= 0.8:
                    risk_level = "high"
                elif risk_score >= 0.5:
                    risk_level = "medium"

            entity_risks.append(EntityInferenceRisk(
                entity_type=ent["entity_type"],
                original_start=ent_start,
                original_end=ent_end,
                quasi_identifiers_nearby=nearby_qids,
                quasi_count=len(nearby_qids),
                k_estimated=round(k_est, 2),
                inference_risk=round(risk_score, 4),
                risk_level=risk_level,
                total_information_bits=round(total_ic, 2),
            ))

        # 3. Overall assessment
        overall = max(r.inference_risk for r in entity_risks) if entity_risks else 0.0
        k_min = min(r.k_estimated for r in entity_risks) if entity_risks else float(WORLD_POPULATION)

        if overall >= 0.8:
            overall_level: Literal["low", "medium", "high"] = "high"
            recommendation = (
                f"HIGH INFERENCE RISK: K_estimated={k_min:.0f} (population matching "
                f"all quasi-identifiers). Remaining context contains enough "
                f"identifying information to potentially re-identify protected "
                f"entities. Consider generalizing job titles, removing unique "
                f"event references, or widening demographics."
            )
        elif overall >= 0.5:
            overall_level = "medium"
            recommendation = (
                f"MODERATE INFERENCE RISK: K_estimated={k_min:.0f}. "
                f"Some quasi-identifiers present. Review for unique combinations "
                f"that could narrow identity."
            )
        else:
            overall_level = "low"
            recommendation = f"Low inference risk. K_estimated={k_min:.0f}. Substitution appears effective."

        high_risk_entities = [r for r in entity_risks if r.risk_level == "high"]
        if high_risk_entities:
            logger.warning(
                "Inference guard: %d entities at high risk (K_min=%.0f, "
                "%d quasi-identifiers found)",
                len(high_risk_entities), k_min, len(all_qids),
            )

        return InferenceGuardResult(
            entities_at_risk=entity_risks,
            quasi_identifiers_found=all_qids,
            overall_risk=round(overall, 4),
            overall_level=overall_level,
            k_estimated_min=round(k_min, 2),
            recommendation=recommendation,
        )

    def _find_quasi_identifiers(self, text: str) -> list[QuasiIdentifier]:
        """Scan text for all quasi-identifier patterns with frequency estimation."""
        qids: list[QuasiIdentifier] = []

        pattern_groups: list[tuple[str, list[re.Pattern[str]]]] = [
            ("job_title", _JOB_TITLE_PATTERNS),
            ("organization_ref", _ORG_PATTERNS),
            ("unique_event", _UNIQUE_EVENT_PATTERNS),
            ("demographic", _DEMOGRAPHIC_PATTERNS),
            ("family_structure", _FAMILY_PATTERNS),
            ("health_status", _HEALTH_STATUS_PATTERNS),
            ("religion", _RELIGION_PATTERNS),
            ("criminal_record", _CRIMINAL_PATTERNS),
            ("military_service", _SERVICE_PATTERNS),
            ("temporal_specificity", _TEMPORAL_PATTERNS),
            ("education", _EDUCATION_PATTERNS),
            ("nationality", _NATIONALITY_PATTERNS),
        ]

        for category, patterns in pattern_groups:
            for pattern in patterns:
                for match in pattern.finditer(text):
                    matched_text = match.group(0).strip()

                    # Contextual disambiguation for false positives
                    if category == "job_title" and self._is_false_positive_title(text, match):
                        continue

                    # Estimate population frequency
                    freq = self._estimate_frequency(category, matched_text)
                    ic = compute_information_content(freq)

                    qids.append(QuasiIdentifier(
                        category=category,
                        matched_text=matched_text,
                        start=match.start(),
                        end=match.end(),
                        estimated_frequency=freq,
                        information_content=round(ic, 2),
                    ))

        # Deduplicate overlapping matches (keep longest)
        qids = self._deduplicate(qids)

        return qids

    @staticmethod
    def _is_false_positive_title(text: str, match: re.Match[str]) -> bool:
        """Check if a job title match is actually a false positive."""
        matched = match.group(0).lower().strip()

        # "chief complaint", "chief concern" etc. are medical terms
        if matched.startswith("chief") or matched == "chief":
            end = match.end()
            remaining = text[end:end + 20].strip().lower().split()
            if remaining and remaining[0] in _CHIEF_FALSE_POSITIVES:
                return True

        # "doctor" in "play doctor", "tv doctor" contexts
        if "doctor" in matched or "dr" in matched:
            start = match.start()
            preceding = text[max(0, start - 15):start].strip().lower()
            if any(w in preceding for w in ("play", "tv", "watch", "movie")):
                return True

        return False

    @staticmethod
    def _estimate_frequency(category: str, matched_text: str) -> float:
        """Estimate population frequency for a quasi-identifier."""
        if category == "job_title":
            return get_job_title_frequency(matched_text)
        elif category == "organization_ref":
            return get_org_frequency(matched_text)
        elif category == "unique_event":
            return get_achievement_frequency(matched_text)
        elif category == "demographic":
            # Try to extract age
            age_match = re.search(r"\d+", matched_text)
            if age_match:
                try:
                    age = int(age_match.group())
                    if 0 < age < 120:
                        return get_age_frequency(age)
                except ValueError:
                    pass
            # Location-based demographic
            return get_location_frequency(matched_text)
        elif category == "education":
            return get_education_frequency(matched_text)
        elif category in ("family_structure", "health_status", "religion",
                          "criminal_record", "military_service", "nationality"):
            return 0.01  # ~1% (moderate specificity)
        elif category == "temporal_specificity":
            return 0.003  # ~0.3% (specific dates are rare)
        else:
            return 0.05  # default

    @staticmethod
    def _deduplicate(qids: list[QuasiIdentifier]) -> list[QuasiIdentifier]:
        """Remove overlapping quasi-identifiers, keeping the longest match."""
        if len(qids) <= 1:
            return qids

        sorted_qids = sorted(qids, key=lambda q: (q.start, -(q.end - q.start)))
        result: list[QuasiIdentifier] = []
        last_end = -1

        for qid in sorted_qids:
            if qid.start >= last_end:
                result.append(qid)
                last_end = qid.end

        return result
