"""
CAPE v2 — Population Frequency Tables for Re-identification Risk.

Provides estimated population frequencies for quasi-identifiers:
  - Job titles (BLS/O*NET employment data)
  - Organization size classes
  - Geographic populations
  - Age distributions
  - Education frequencies

Used by:
  - InferenceGuard v2: compute K_estimated (anonymity set size)
  - ContextPerturber: compute information content IC = -log2(P)
  - AdversarialProber: verify anonymization sufficiency

All data is static and loaded at import time (~50KB in memory).
"""

from __future__ import annotations

import math
import re

# World population estimate (2025)
WORLD_POPULATION = 8_100_000_000

# ---------------------------------------------------------------------------
# Job title frequencies (fraction of working-age population)
# ---------------------------------------------------------------------------
# Source: Approximated from BLS Occupational Employment Statistics,
# O*NET occupational data, and LinkedIn workforce reports.

_JOB_TITLE_FREQ: dict[str, float] = {
    # C-suite (very rare)
    "ceo": 0.00005, "chief executive officer": 0.00005,
    "cto": 0.00003, "chief technology officer": 0.00003,
    "cfo": 0.00003, "chief financial officer": 0.00003,
    "coo": 0.00002, "chief operating officer": 0.00002,
    "cio": 0.00002, "chief information officer": 0.00002,
    "cso": 0.00001, "chief security officer": 0.00001,
    "cmo": 0.00002, "chief marketing officer": 0.00002,

    # Senior leadership
    "vice president": 0.001, "vp": 0.001,
    "director": 0.005, "head of": 0.002,
    "managing director": 0.0005,
    "partner": 0.002,

    # Management
    "manager": 0.02, "lead": 0.01,
    "supervisor": 0.01, "coordinator": 0.008,
    "team lead": 0.005,

    # Professional titles
    "founder": 0.0005, "co-founder": 0.0003,
    "professor": 0.001, "associate professor": 0.0005,
    "assistant professor": 0.0005,
    "doctor": 0.003, "dr": 0.003, "physician": 0.003,
    "surgeon": 0.001, "nurse": 0.01,
    "attorney": 0.004, "lawyer": 0.004,
    "judge": 0.0003, "justice": 0.00001,
    "senator": 0.00001, "governor": 0.000006,
    "mayor": 0.00005, "minister": 0.0001,
    "ambassador": 0.00001,

    # Engineering/tech
    "engineer": 0.02, "senior engineer": 0.008,
    "software engineer": 0.005, "principal engineer": 0.001,
    "architect": 0.003, "data scientist": 0.002,
    "analyst": 0.015, "consultant": 0.01,
    "developer": 0.01, "researcher": 0.003,

    # General
    "specialist": 0.02, "associate": 0.03,
    "assistant": 0.03, "intern": 0.01,
    "representative": 0.02,
}

# ---------------------------------------------------------------------------
# Organization size frequency (fraction of all organizations)
# ---------------------------------------------------------------------------
# Approximation: most company names are unique identifiers

_DEFAULT_ORG_FREQUENCY = 1e-6  # 1 in a million (conservative for named orgs)

# Well-known organizations with higher mention frequency
_KNOWN_ORG_FREQ: dict[str, float] = {
    "google": 0.01, "apple": 0.01, "microsoft": 0.01,
    "amazon": 0.01, "meta": 0.005, "facebook": 0.005,
    "netflix": 0.003, "tesla": 0.005, "openai": 0.003,
    "anthropic": 0.001, "ibm": 0.003, "oracle": 0.002,
    "salesforce": 0.002, "adobe": 0.002, "intel": 0.003,
    "nvidia": 0.003, "samsung": 0.005, "toyota": 0.003,
    "walmart": 0.005, "bank of america": 0.002,
    "jpmorgan": 0.002, "goldman sachs": 0.001,
}

# ---------------------------------------------------------------------------
# Geographic population frequencies
# ---------------------------------------------------------------------------

_LOCATION_POP: dict[str, int] = {
    # Countries (top 20)
    "china": 1_400_000_000, "india": 1_420_000_000,
    "united states": 335_000_000, "indonesia": 275_000_000,
    "pakistan": 230_000_000, "brazil": 215_000_000,
    "nigeria": 220_000_000, "bangladesh": 170_000_000,
    "russia": 144_000_000, "japan": 125_000_000,
    "germany": 84_000_000, "united kingdom": 68_000_000,
    "france": 68_000_000, "italy": 60_000_000,
    "canada": 40_000_000, "australia": 26_000_000,
    "switzerland": 9_000_000, "singapore": 6_000_000,
    "israel": 9_500_000, "new zealand": 5_200_000,

    # Major cities
    "new york": 8_300_000, "los angeles": 3_900_000,
    "chicago": 2_700_000, "london": 9_000_000,
    "tokyo": 14_000_000, "paris": 2_200_000,
    "berlin": 3_700_000, "mumbai": 21_000_000,
    "beijing": 21_500_000, "shanghai": 25_000_000,
    "san francisco": 870_000, "seattle": 750_000,
    "boston": 700_000, "austin": 1_000_000,
    "zurich": 430_000, "silicon valley": 3_000_000,
    "dubai": 3_500_000, "toronto": 2_800_000,
    "sydney": 5_300_000, "bangalore": 12_000_000,
    "tel aviv": 460_000, "amsterdam": 900_000,
}

# ---------------------------------------------------------------------------
# Age distribution frequencies
# ---------------------------------------------------------------------------

_AGE_FREQ: dict[int, float] = {}
# Approximate uniform distribution across working ages (18-80)
for _age in range(18, 81):
    _AGE_FREQ[_age] = 1.0 / 63  # ~1.6% per year

# Adjust for actual demographic bulges
for _age in range(25, 40):
    _AGE_FREQ[_age] = 1.0 / 50  # ~2% (larger cohort)
for _age in range(65, 81):
    _AGE_FREQ[_age] = 1.0 / 80  # ~1.25% (smaller cohort)

# ---------------------------------------------------------------------------
# Education frequency (fraction of population with degree from institution)
# ---------------------------------------------------------------------------

_EDUCATION_FREQ: dict[str, float] = {
    # Highly unique institutions
    "mit": 0.00002, "stanford": 0.00003,
    "harvard": 0.00003, "yale": 0.00002,
    "princeton": 0.00001, "oxford": 0.00003,
    "cambridge": 0.00003, "caltech": 0.000005,
    "iit": 0.0001, "iim": 0.00005,

    # Large universities
    "university of california": 0.001,
    "state university": 0.01,
    "community college": 0.02,

    # Degree types
    "phd": 0.02, "doctorate": 0.02,
    "masters": 0.10, "mba": 0.03,
    "md": 0.003, "jd": 0.005,
}

# ---------------------------------------------------------------------------
# Achievement/award frequencies
# ---------------------------------------------------------------------------

_ACHIEVEMENT_FREQ: dict[str, float] = {
    "nobel": 1e-8, "pulitzer": 1e-7, "turing": 1e-8,
    "fields medal": 1e-8, "peace prize": 1e-8,
    "academy award": 1e-6, "oscar": 1e-6,
    "grammy": 1e-5, "emmy": 1e-5,
    "startup award": 1e-4, "innovation award": 1e-4,
    "employee of the year": 1e-3,
    "best paper": 1e-4,
}


# ---------------------------------------------------------------------------
# Public API: frequency lookup functions
# ---------------------------------------------------------------------------

_JOB_TITLE_PATTERN = re.compile(
    r"\b(?:chief\s+\w+\s+officer|ceo|cto|cfo|coo|cio|cso|cmo|"
    r"vice\s+president|vp|director|head\s+of|manager|lead|founder|"
    r"co-founder|professor|dr\.?|doctor|surgeon|judge|senator|"
    r"governor|mayor|engineer|analyst|consultant|nurse|attorney|"
    r"lawyer|architect|researcher|developer|specialist|minister|"
    r"ambassador)\b",
    re.IGNORECASE,
)


def get_job_title_frequency(text: str) -> float:
    """Estimate the population frequency of a job title mention."""
    lower = text.lower().strip()
    if lower in _JOB_TITLE_FREQ:
        return _JOB_TITLE_FREQ[lower]
    # Check for partial matches
    for title, freq in _JOB_TITLE_FREQ.items():
        if title in lower:
            return freq
    return 0.05  # default: ~5% (common/generic role)


def get_org_frequency(org_name: str) -> float:
    """Estimate the population frequency of an organization reference."""
    lower = org_name.lower().strip()
    if lower in _KNOWN_ORG_FREQ:
        return _KNOWN_ORG_FREQ[lower]
    return _DEFAULT_ORG_FREQUENCY


def get_location_frequency(location: str) -> float:
    """Estimate the fraction of world population in a location."""
    lower = location.lower().strip()
    if lower in _LOCATION_POP:
        return _LOCATION_POP[lower] / WORLD_POPULATION
    # Unknown location: assume small city (~100K people)
    return 100_000 / WORLD_POPULATION


def get_age_frequency(age: int) -> float:
    """Estimate the fraction of population at a specific age."""
    if age in _AGE_FREQ:
        return _AGE_FREQ[age]
    if 0 <= age < 18:
        return 0.012  # ~1.2% per year for minors
    if age > 80:
        return 0.005  # ~0.5% for elderly
    return 0.016  # default


def get_education_frequency(text: str) -> float:
    """Estimate the fraction of population with this educational background."""
    lower = text.lower().strip()
    for keyword, freq in _EDUCATION_FREQ.items():
        if keyword in lower:
            return freq
    return 0.1  # ~10% (generic education mention)


def get_achievement_frequency(text: str) -> float:
    """Estimate the fraction of population with this achievement."""
    lower = text.lower().strip()
    for keyword, freq in _ACHIEVEMENT_FREQ.items():
        if keyword in lower:
            return freq
    return 0.01  # ~1% (generic achievement)


def compute_information_content(probability: float) -> float:
    """
    Compute information content: IC = -log2(P).

    Higher IC = more identifying (rarer in population).
    IC(1e-8) = 26.6 bits (Nobel prize winner)
    IC(0.02) = 5.6 bits (age = 42)
    IC(0.1) = 3.3 bits (generic education)
    """
    if probability <= 0:
        return 30.0  # cap at 30 bits (effectively unique)
    if probability >= 1.0:
        return 0.0
    return -math.log2(probability)


def estimate_anonymity_set(
    quasi_identifier_probabilities: list[float],
    population: int = WORLD_POPULATION,
) -> float:
    """
    Estimate K (anonymity set size) given quasi-identifier probabilities.

    K = population × Π P(qi) for each quasi-identifier qi.

    This is the expected number of people in the world population who
    match ALL the given quasi-identifiers simultaneously.

    K < 10: HIGH risk (practically unique)
    K < 1000: MEDIUM risk (small anonymity set)
    K >= 1000: LOW risk (large anonymity set)
    """
    if not quasi_identifier_probabilities:
        return float(population)

    k = float(population)
    for p in quasi_identifier_probabilities:
        k *= max(p, 1e-10)  # prevent zero

    return max(k, 0.01)  # floor at 0.01
