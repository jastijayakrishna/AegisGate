"""
CAPE Stage 3 — Contextual Perturbation Engine (PROPRIETARY).

Minimum-Entropy Context Perturbation (MECP): After entity substitution,
this stage analyzes and perturbs the SURROUNDING CONTEXT to prevent
inference-based re-identification.

The fundamental insight: replacing "John Smith" with "Michael Davis"
doesn't help when the text says "the CTO of AegisGate who won the
2024 Turing Award." This stage generalizes such identifying context.

Algorithm:
  1. Identify "re-identification anchors" (job+org, achievement, demo combo)
  2. Compute information content IC = -log2(P) for each anchor
  3. If total IC exceeds threshold, apply minimum perturbation:
     - Generalize job titles: "CTO of AegisGate" → "executive at a tech company"
     - Remove unique events: "won the 2024 Turing Award" → "received an industry award"
     - Widen demographics: "42-year-old from Zurich" → "in their 40s, based in Europe"
  4. Record perturbations for audit trail

This is the key differentiator vs ALL competitors (Nightfall, Lakera,
Skyflow, etc.) — no one else perturbs context.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from src.pipeline.frequency_tables import (
    compute_information_content,
    get_achievement_frequency,
    get_age_frequency,
    get_job_title_frequency,
    get_location_frequency,
    get_org_frequency,
)

logger = logging.getLogger("aegisgate.cape.context_perturber")


# ---------------------------------------------------------------------------
# Perturbation map (audit trail)
# ---------------------------------------------------------------------------

@dataclass
class Perturbation:
    """A single perturbation applied to the text."""
    original: str
    replacement: str
    start: int
    end: int
    category: str           # "job_title", "organization", "achievement", etc.
    information_reduced: float  # bits of information removed


@dataclass
class PerturbationMap:
    """Record of all perturbations applied, for audit trail."""
    perturbations: list[Perturbation] = field(default_factory=list)
    total_ic_before: float = 0.0
    total_ic_after: float = 0.0
    anchors_found: int = 0
    anchors_perturbed: int = 0

    @property
    def size(self) -> int:
        return len(self.perturbations)


# ---------------------------------------------------------------------------
# Generalization rules
# ---------------------------------------------------------------------------

# Job title → generalized form
_JOB_GENERALIZATIONS: dict[str, str] = {
    "ceo": "a senior executive",
    "chief executive officer": "a senior executive",
    "cto": "a technology executive",
    "chief technology officer": "a technology executive",
    "cfo": "a finance executive",
    "chief financial officer": "a finance executive",
    "coo": "an operations executive",
    "chief operating officer": "an operations executive",
    "cio": "a technology executive",
    "chief information officer": "a technology executive",
    "cso": "a security executive",
    "chief security officer": "a security executive",
    "cmo": "a marketing executive",
    "chief marketing officer": "a marketing executive",
    "vice president": "a senior leader",
    "vp": "a senior leader",
    "managing director": "a senior leader",
    "director": "a leader",
    "head of": "a leader in",
    "founder": "an entrepreneur",
    "co-founder": "an entrepreneur",
    "partner": "a senior professional",
}

# Location → generalized region
_REGION_MAP: dict[str, str] = {
    # US cities → regions
    "san francisco": "the Western US", "silicon valley": "the Western US",
    "los angeles": "the Western US", "seattle": "the Western US",
    "new york": "the Eastern US", "boston": "the Eastern US",
    "chicago": "the Midwest", "austin": "the Southern US",
    # European cities → regions
    "london": "Western Europe", "paris": "Western Europe",
    "berlin": "Central Europe", "zurich": "Central Europe",
    "amsterdam": "Western Europe", "dublin": "Western Europe",
    # Asian cities → regions
    "tokyo": "East Asia", "beijing": "East Asia",
    "shanghai": "East Asia", "bangalore": "South Asia",
    "mumbai": "South Asia", "singapore": "Southeast Asia",
    "tel aviv": "the Middle East", "dubai": "the Middle East",
    # Other
    "sydney": "Oceania", "toronto": "North America",
}

# Achievement patterns → generalized forms
_ACHIEVEMENT_GENERALIZATIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:won|received|awarded)\s+(?:the\s+)?(?:\d{4}\s+)?(?:Nobel|Pulitzer|Turing|Fields)\s+(?:Prize|Medal|Award)", re.I),
     "received a prestigious award"),
    (re.compile(r"\b(?:won|received|awarded)\s+(?:the\s+)?(?:\d{4}\s+)?[\w\s]*(?:award|prize|medal|fellowship)", re.I),
     "received an industry award"),
    (re.compile(r"\b(?:first|only|youngest|oldest)\s+(?:person|woman|man|individual)\s+(?:to|who)\s+[\w\s]+", re.I),
     "achieved a notable milestone"),
    (re.compile(r"\b(?:keynote|plenary)\s+(?:speaker|address)\s+(?:at|for)\s+[\w\s]+", re.I),
     "a conference speaker"),
    (re.compile(r"\b(?:patented|invented|discovered|pioneered)\s+[\w\s]+", re.I),
     "developed innovative work"),
]

# Age patterns → generalized ranges
_AGE_RANGES: list[tuple[int, int, str]] = [
    (18, 24, "in their early 20s"),
    (25, 34, "in their late 20s to early 30s"),
    (35, 44, "in their late 30s to early 40s"),
    (45, 54, "in their late 40s to early 50s"),
    (55, 64, "in their late 50s to early 60s"),
    (65, 100, "of retirement age"),
]


# ---------------------------------------------------------------------------
# Anchor detection patterns
# ---------------------------------------------------------------------------

_JOB_ORG_PATTERN = re.compile(
    r"\b(?:the\s+)?(?:chief\s+\w+\s+officer|ceo|cto|cfo|coo|cio|cso|cmo|"
    r"vice\s+president|vp|director|head\s+of|founder|co-founder|partner|"
    r"managing\s+director)"
    r"\s+(?:of|at|for)\s+"
    r"([A-Z][\w]+(?:\s+[A-Z][\w]+){0,3})",
    re.IGNORECASE,
)

_AGE_PATTERN = re.compile(
    r"\b(\d{1,3})[\s-]?(?:year[\s-]?old|yo|years\s+old)\b",
    re.IGNORECASE,
)

_LOCATION_PATTERN = re.compile(
    r"\b(?:from|in|based\s+in|lives?\s+in|resides?\s+in)\s+"
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
)

_EDUCATION_PATTERN = re.compile(
    r"\b(?:graduated?\s+from|studied\s+at|attended|enrolled\s+at)\s+"
    r"([A-Z][\w]+(?:\s+[A-Z][\w]+){0,3})",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Context Perturber
# ---------------------------------------------------------------------------


class ContextPerturber:
    """
    Perturbs surrounding context to prevent inference-based re-identification.

    This is the MECP (Minimum-Entropy Context Perturbation) algorithm.
    It applies the minimum generalization needed to reduce information
    content below the threshold, preserving as much context as possible
    for LLM reasoning quality.
    """

    def __init__(
        self,
        ic_threshold: float = 15.0,
        enabled: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        ic_threshold : float
            Maximum total information content (bits) allowed for
            quasi-identifiers near any protected entity.
            Default 15.0 bits ≈ anonymity set of ~32K people.
        enabled : bool
            Master switch for perturbation.
        """
        self._ic_threshold = ic_threshold
        self._enabled = enabled

    def perturb(
        self,
        text: str,
        protected_entities: list[dict],
    ) -> tuple[str, PerturbationMap]:
        """
        Analyze and perturb context to reduce re-identification risk.

        Parameters
        ----------
        text : str
            Text AFTER semantic substitution (fake values in place).
        protected_entities : list[dict]
            Entities that were protected.

        Returns
        -------
        (perturbed_text, PerturbationMap)
        """
        pmap = PerturbationMap()

        if not self._enabled or not protected_entities:
            return text, pmap

        # 1. Find all re-identification anchors
        anchors = self._find_anchors(text)
        pmap.anchors_found = len(anchors)

        if not anchors:
            return text, pmap

        # 2. Compute total IC
        total_ic = sum(a["ic"] for a in anchors)
        pmap.total_ic_before = round(total_ic, 2)

        if total_ic <= self._ic_threshold:
            pmap.total_ic_after = round(total_ic, 2)
            return text, pmap

        # 3. Sort anchors by IC (highest first) — perturb most identifying first
        anchors.sort(key=lambda a: a["ic"], reverse=True)

        # 4. Apply perturbations until IC drops below threshold
        result = text
        remaining_ic = total_ic
        offset = 0  # track text length changes from replacements

        for anchor in anchors:
            if remaining_ic <= self._ic_threshold:
                break

            generalized = self._generalize(anchor)
            if generalized is None:
                continue

            # Adjust positions for previous replacements
            adj_start = anchor["start"] + offset
            adj_end = anchor["end"] + offset

            # Verify the original text is still at the expected position
            if result[adj_start:adj_end] != anchor["text"]:
                # Text has shifted — try to find it
                idx = result.find(anchor["text"])
                if idx == -1:
                    continue
                adj_start = idx
                adj_end = idx + len(anchor["text"])

            # Apply perturbation
            result = result[:adj_start] + generalized + result[adj_end:]
            offset += len(generalized) - len(anchor["text"])

            # Compute IC of generalized form
            new_freq = self._estimate_generalized_frequency(anchor["category"], generalized)
            new_ic = compute_information_content(new_freq)
            ic_reduced = anchor["ic"] - new_ic
            remaining_ic -= ic_reduced

            pmap.perturbations.append(Perturbation(
                original=anchor["text"],
                replacement=generalized,
                start=anchor["start"],
                end=anchor["end"],
                category=anchor["category"],
                information_reduced=round(ic_reduced, 2),
            ))
            pmap.anchors_perturbed += 1

        pmap.total_ic_after = round(remaining_ic, 2)

        if pmap.anchors_perturbed > 0:
            logger.info(
                "Context perturbation: %d/%d anchors generalized, "
                "IC reduced from %.1f to %.1f bits",
                pmap.anchors_perturbed, pmap.anchors_found,
                pmap.total_ic_before, pmap.total_ic_after,
            )

        return result, pmap

    def _find_anchors(self, text: str) -> list[dict]:
        """Find re-identification anchors in the text."""
        anchors: list[dict] = []

        # Job + Organization combos
        for m in _JOB_ORG_PATTERN.finditer(text):
            org = m.group(1)
            title_text = m.group(0)
            title_freq = get_job_title_frequency(title_text)
            org_freq = get_org_frequency(org)
            combined_freq = title_freq * org_freq
            ic = compute_information_content(combined_freq)
            anchors.append({
                "text": m.group(0), "start": m.start(), "end": m.end(),
                "category": "job_org", "frequency": combined_freq, "ic": ic,
            })

        # Achievements
        for pattern, _ in _ACHIEVEMENT_GENERALIZATIONS:
            for m in pattern.finditer(text):
                freq = get_achievement_frequency(m.group(0))
                ic = compute_information_content(freq)
                anchors.append({
                    "text": m.group(0), "start": m.start(), "end": m.end(),
                    "category": "achievement", "frequency": freq, "ic": ic,
                })

        # Age + Location combos
        for age_m in _AGE_PATTERN.finditer(text):
            try:
                age = int(age_m.group(1))
            except ValueError:
                continue
            age_freq = get_age_frequency(age)
            ic = compute_information_content(age_freq)
            anchors.append({
                "text": age_m.group(0), "start": age_m.start(), "end": age_m.end(),
                "category": "age", "frequency": age_freq, "ic": ic,
            })

        for loc_m in _LOCATION_PATTERN.finditer(text):
            location = loc_m.group(1)
            freq = get_location_frequency(location)
            ic = compute_information_content(freq)
            anchors.append({
                "text": loc_m.group(0), "start": loc_m.start(), "end": loc_m.end(),
                "category": "location", "frequency": freq, "ic": ic,
            })

        # Education
        for edu_m in _EDUCATION_PATTERN.finditer(text):
            freq = 0.001  # educated at a specific institution
            ic = compute_information_content(freq)
            anchors.append({
                "text": edu_m.group(0), "start": edu_m.start(), "end": edu_m.end(),
                "category": "education", "frequency": freq, "ic": ic,
            })

        # Deduplicate overlapping anchors (keep highest IC)
        anchors.sort(key=lambda a: (a["start"], -a["ic"]))
        deduped: list[dict] = []
        last_end = -1
        for a in anchors:
            if a["start"] >= last_end:
                deduped.append(a)
                last_end = a["end"]

        return deduped

    def _generalize(self, anchor: dict) -> str | None:
        """Generate a generalized replacement for an anchor."""
        category = anchor["category"]
        text = anchor["text"]

        if category == "job_org":
            return self._generalize_job_org(text)
        elif category == "achievement":
            return self._generalize_achievement(text)
        elif category == "age":
            return self._generalize_age(text)
        elif category == "location":
            return self._generalize_location(text)
        elif category == "education":
            return self._generalize_education(text)

        return None

    @staticmethod
    def _generalize_job_org(text: str) -> str:
        """Generalize a job+org anchor."""
        lower = text.lower()

        # Find the job title portion
        for title, generalized in _JOB_GENERALIZATIONS.items():
            if title in lower:
                return f"{generalized} at a company"

        return "a professional at an organization"

    @staticmethod
    def _generalize_achievement(text: str) -> str:
        """Generalize an achievement anchor."""
        for pattern, replacement in _ACHIEVEMENT_GENERALIZATIONS:
            if pattern.search(text):
                return replacement
        return "achieved a notable accomplishment"

    @staticmethod
    def _generalize_age(text: str) -> str:
        """Generalize an age anchor to a range."""
        age_match = _AGE_PATTERN.search(text)
        if not age_match:
            return text

        try:
            age = int(age_match.group(1))
        except ValueError:
            return text

        for low, high, label in _AGE_RANGES:
            if low <= age <= high:
                return label

        return "of working age"

    @staticmethod
    def _generalize_location(text: str) -> str:
        """Generalize a location to a region."""
        # Extract just the location name
        loc_match = _LOCATION_PATTERN.search(text)
        if not loc_match:
            return text

        location = loc_match.group(1).lower()
        prefix = text[:loc_match.start(1)]

        # Check region map
        for city, region in _REGION_MAP.items():
            if city in location:
                return f"{prefix}{region}"

        return f"{prefix}a metropolitan area"

    @staticmethod
    def _generalize_education(text: str) -> str:
        """Generalize an education anchor."""
        return "attended a university"

    @staticmethod
    def _estimate_generalized_frequency(category: str, generalized: str) -> float:
        """Estimate the frequency of a generalized term."""
        # Generalized terms are much more common → higher frequency → lower IC
        if category == "job_org":
            return 0.01  # ~1% of population are executives at companies
        elif category == "achievement":
            return 0.1  # ~10% received "an industry award"
        elif category == "age":
            return 0.15  # ~15% "in their 40s"
        elif category == "location":
            return 0.1  # ~10% "based in Western Europe"
        elif category == "education":
            return 0.3  # ~30% "attended a university"
        return 0.1
