"""Keyword heuristic-based prompt content classifier for AegisGate.

Categorises prompt content into data-type categories using weighted keyword
and pattern matching.  No ML models, no external APIs, no GPU required.
Every decision is fast (< 10 ms), deterministic, and fully explainable via
the ``matched_indicators`` list returned with each category match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.models.schemas import CategoryMatch, ClassificationResult

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def _word_count(text: str) -> int:
    """Fast approximate word count."""
    return len(_WHITESPACE_RE.split(text.strip())) if text.strip() else 0


def _has_non_latin_majority(text: str) -> bool:
    """Return True when > 50 % of alpha characters are outside Basic Latin."""
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if len(alpha_chars) < 5:
        return False
    non_latin = sum(1 for ch in alpha_chars if ord(ch) > 0x024F)
    return non_latin / len(alpha_chars) > 0.50


# ---------------------------------------------------------------------------
# Category definition
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class _CategorySpec:
    """Immutable specification for a single content category."""

    name: str
    keywords: tuple[str, ...]
    patterns: tuple[re.Pattern[str], ...]
    high_confidence_phrases: tuple[str, ...]
    risk_score: float
    min_indicators: int  # keyword/pattern hits required to classify


# ---------------------------------------------------------------------------
# Category registry  (order does NOT matter; all are evaluated)
# ---------------------------------------------------------------------------

_CATEGORIES: tuple[_CategorySpec, ...] = (
    _CategorySpec(
        name="credentials",
        keywords=(
            "password",
            "secret",
            "api key",
            "token",
            "private key",
            "certificate",
            "credential",
            "login",
            "authentication",
        ),
        patterns=(
            re.compile(r"(?i)api[_\-]?key\s*[:=]"),
            re.compile(r"(?i)secret[_\-]?key\s*[:=]"),
            re.compile(r"(?i)bearer\s+[A-Za-z0-9\-_.]+"),
            re.compile(r"(?i)password\s*[:=]"),
            re.compile(r"-----BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-----"),
            re.compile(r"(?i)access[_\-]?token\s*[:=]"),
        ),
        high_confidence_phrases=(),
        risk_score=1.0,
        min_indicators=1,  # ANY indicator triggers
    ),
    _CategorySpec(
        name="medical_data",
        keywords=(
            "patient",
            "diagnosis",
            "prescription",
            "medical record",
            "icd-10",
            "cpt code",
            "hipaa",
            "phi",
            "treatment",
            "symptoms",
            "clinical",
            "medication",
            "dosage",
            "lab results",
            "radiology",
            "prognosis",
        ),
        patterns=(
            re.compile(r"(?i)\bICD[\-\s]?10\b"),
            re.compile(r"(?i)\bCPT[\-\s]?code\b"),
            re.compile(r"(?i)\bHIPAA\b"),
        ),
        high_confidence_phrases=(
            "protected health information",
            "electronic health record",
            "medical history",
        ),
        risk_score=0.9,
        min_indicators=2,
    ),
    _CategorySpec(
        name="financial_data",
        keywords=(
            "revenue",
            "profit",
            "loss",
            "balance sheet",
            "p&l",
            "ebitda",
            "quarterly",
            "fiscal",
            "earnings",
            "dividend",
            "stock",
            "valuation",
            "arr",
            "mrr",
            "burn rate",
            "runway",
            "cap table",
            "series a",
            "investment",
            "portfolio",
        ),
        patterns=(
            re.compile(r"\$\s?\d[\d,]*\.?\d*"),             # $1,234.56
            re.compile(r"[€£¥]\s?\d[\d,]*\.?\d*"),          # other currencies
            re.compile(r"(?i)\bFY\s?20\d{2}\b"),            # FY2024
            re.compile(r"(?i)\bQ[1-4]\s?20\d{2}\b"),        # Q3 2024
            re.compile(r"(?i)\bQ[1-4]\b"),                  # Q3
        ),
        high_confidence_phrases=(
            "income statement",
            "cash flow statement",
            "annual report",
        ),
        risk_score=0.8,
        min_indicators=2,
    ),
    _CategorySpec(
        name="hr_data",
        keywords=(
            "employee",
            "salary",
            "compensation",
            "performance review",
            "termination",
            "hiring",
            "resume",
            "cv",
            "background check",
            "benefits",
            "pto",
            "disciplinary",
            "promotion",
            "org chart",
        ),
        patterns=(
            re.compile(r"(?i)\bbase\s+salary\b"),
            re.compile(r"(?i)\bannual\s+compensation\b"),
            re.compile(r"(?i)\bstock\s+options?\b"),
        ),
        high_confidence_phrases=(
            "offer letter",
            "employment agreement",
            "severance package",
        ),
        risk_score=0.8,
        min_indicators=2,
    ),
    _CategorySpec(
        name="legal_data",
        keywords=(
            "contract",
            "agreement",
            "clause",
            "liability",
            "indemnification",
            "terms and conditions",
            "plaintiff",
            "defendant",
            "litigation",
            "settlement",
            "attorney",
            "counsel",
            "deposition",
            "subpoena",
            "court order",
        ),
        patterns=(
            re.compile(r"(?i)\bsection\s+\d+\.\d+\b"),
            re.compile(r"(?i)\bhereinafter\b"),
            re.compile(r"(?i)\bwhereas\b"),
        ),
        high_confidence_phrases=(
            "non-disclosure agreement",
            "master services agreement",
            "statement of work",
        ),
        risk_score=0.7,
        min_indicators=2,
    ),
    _CategorySpec(
        name="customer_data",
        keywords=(
            "customer",
            "client",
            "user data",
            "account number",
            "subscriber",
            "customer id",
            "crm",
            "customer list",
            "churn",
            "retention",
            "nps",
            "support ticket",
            "complaint",
        ),
        patterns=(
            re.compile(r"(?i)\bcustomer[\s_\-]?id\b"),
            re.compile(r"(?i)\baccount[\s_\-]?number\b"),
            re.compile(r"(?i)\bsubscriber[\s_\-]?id\b"),
        ),
        high_confidence_phrases=(
            "customer database",
            "client roster",
        ),
        risk_score=0.7,
        min_indicators=2,
    ),
    _CategorySpec(
        name="internal_documents",
        keywords=(
            "confidential",
            "internal only",
            "not for distribution",
            "proprietary",
            "trade secret",
            "nda",
            "draft",
            "internal memo",
            "board meeting",
            "strategy document",
            "roadmap",
        ),
        patterns=(
            re.compile(r"\bCONFIDENTIAL\b"),         # literal caps
            re.compile(r"\bINTERNAL\s+ONLY\b"),       # literal caps
            re.compile(r"(?i)\bdo\s+not\s+distribute\b"),
        ),
        high_confidence_phrases=(
            "company confidential",
            "internal use only",
        ),
        risk_score=0.6,
        min_indicators=2,
    ),
    _CategorySpec(
        name="source_code",
        keywords=(
            "function",
            "class",
            "def ",
            "import ",
            "const ",
            "var ",
            "let ",
            "return ",
            "if (",
            "for (",
            "while (",
            "console.log",
            "print(",
            "system.out",
            "#include",
            "public static",
        ),
        patterns=(
            re.compile(r"```"),                              # code block
            re.compile(r"(?m)^[ \t]{2,}\S"),                 # indentation
            re.compile(r";\s*$", re.MULTILINE),              # semicolons EOL
            re.compile(r"\{[^}]*\}"),                        # curly blocks
            re.compile(r"=>"),                                # arrow functions
            re.compile(r"(?i)\bfunction\s+\w+\s*\("),        # function decl
        ),
        high_confidence_phrases=(
            "def __init__",
            "public class",
            "func main()",
            "package main",
            "#!/bin/bash",
            "select * from",
            "create table",
        ),
        risk_score=0.5,
        min_indicators=3,
    ),
)

# Pre-built name -> spec lookup
_CATEGORY_MAP: dict[str, _CategorySpec] = {spec.name: spec for spec in _CATEGORIES}

# All recognised category names (including "general")
ALL_CATEGORY_NAMES: frozenset[str] = frozenset(
    spec.name for spec in _CATEGORIES
) | frozenset({"general"})

# Risk score for "general" (fallback)
_GENERAL_RISK: float = 0.1

# ---------------------------------------------------------------------------
# PII-type to category boost mapping
# ---------------------------------------------------------------------------

_PII_CREDENTIAL_TYPES: frozenset[str] = frozenset({
    "AWS_KEY",
    "GITHUB_TOKEN",
    "API_KEY",
    "PRIVATE_KEY",
})

_PII_BOOSTS: dict[str, list[tuple[str, float]]] = {
    "CREDIT_CARD":          [("financial_data", 0.3)],
    "US_BANK_NUMBER":       [("financial_data", 0.3)],
    "US_SSN":               [("hr_data", 0.3), ("customer_data", 0.3)],
    "DATABASE_CONNECTION":  [("credentials", 0.5)],
}


def _compute_pii_boosts(
    pii_types: list[str],
) -> tuple[dict[str, float], set[str]]:
    """Return (category -> confidence boost, auto_classify_categories)."""
    boosts: dict[str, float] = {}
    auto_classify: set[str] = set()

    # Check for customer-data PII combo (PERSON + EMAIL + PHONE)
    pii_set = frozenset(pii_types)
    if {"PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"}.issubset(pii_set):
        boosts["customer_data"] = boosts.get("customer_data", 0.0) + 0.3

    for pii_type in pii_types:
        # Credential auto-classify
        if pii_type in _PII_CREDENTIAL_TYPES:
            auto_classify.add("credentials")
            continue

        # Explicit boosts
        if pii_type in _PII_BOOSTS:
            for cat, amount in _PII_BOOSTS[pii_type]:
                boosts[cat] = boosts.get(cat, 0.0) + amount

    return boosts, auto_classify


# ---------------------------------------------------------------------------
# Public classifier
# ---------------------------------------------------------------------------

class PromptClassifier:
    """Keyword-heuristic prompt content classifier.

    Categorises text into one or more data-type categories using fast,
    deterministic weighted keyword and regex pattern matching.

    Parameters
    ----------
    enabled_categories:
        Optional allow-list of category names.  When provided, only these
        categories are evaluated (``"general"`` is always implicitly
        available as the fallback).  Pass ``None`` to enable all categories.
    """

    __slots__ = ("_specs",)

    def __init__(self, enabled_categories: list[str] | None = None) -> None:
        if enabled_categories is not None:
            enabled = frozenset(enabled_categories)
            self._specs: tuple[_CategorySpec, ...] = tuple(
                spec for spec in _CATEGORIES if spec.name in enabled
            )
        else:
            self._specs = _CATEGORIES

    # ---- internal scanning -------------------------------------------------

    @staticmethod
    def _scan_category(
        spec: _CategorySpec,
        text_lower: str,
        text_original: str,
    ) -> tuple[list[str], int]:
        """Return (matched_indicators, count) for a single category."""
        matched: list[str] = []

        # --- high-confidence phrases (checked first, on lower-cased text) ---
        for phrase in spec.high_confidence_phrases:
            if phrase in text_lower:
                matched.append(f"high:{phrase}")

        # --- keyword scan (lower-cased text) --------------------------------
        for kw in spec.keywords:
            if kw in text_lower:
                matched.append(f"kw:{kw}")

        # --- regex pattern scan (original text to preserve case for caps) ---
        for pat in spec.patterns:
            m = pat.search(text_original)
            if m:
                indicator_label = pat.pattern[:60]
                matched.append(f"pat:{indicator_label}")

        return matched, len(matched)

    # ---- public API --------------------------------------------------------

    def classify(
        self,
        text: str,
        pii_types_found: list[str] | None = None,
    ) -> ClassificationResult:
        """Classify *text* into content categories.

        Parameters
        ----------
        text:
            The raw prompt (or response) string to classify.
        pii_types_found:
            Optional list of PII entity type strings already detected
            by a preceding pipeline stage.  Used to boost or auto-classify
            certain categories.

        Returns
        -------
        ClassificationResult
            Contains all matched categories, primary category, risk score,
            and metadata.
        """
        metadata: dict[str, Any] = {}

        # -- empty text ------------------------------------------------------
        if not text or not text.strip():
            return ClassificationResult(
                categories=[
                    CategoryMatch(
                        category="general",
                        confidence=0.0,
                        matched_indicators=[],
                        indicator_count=0,
                    )
                ],
                primary_category="general",
                risk_score=0.0,
                metadata={"empty_input": True},
            )

        # -- non-English heuristic -------------------------------------------
        if _has_non_latin_majority(text):
            metadata["language_uncertain"] = True

        # -- short-text flag --------------------------------------------------
        word_ct = _word_count(text)
        short_text = word_ct < 10

        # -- prepare text forms for scanning ---------------------------------
        text_lower = text.lower()
        text_original = text

        # -- PII integration: boosts & auto-classify -------------------------
        pii_boosts: dict[str, float] = {}
        pii_auto: set[str] = set()
        if pii_types_found:
            pii_boosts, pii_auto = _compute_pii_boosts(pii_types_found)
            metadata["pii_types_used"] = pii_types_found

        # -- scan every enabled category -------------------------------------
        matches: list[CategoryMatch] = []

        for spec in self._specs:
            matched_indicators, count = self._scan_category(
                spec, text_lower, text_original,
            )

            # Determine effective confidence
            # Base confidence scales with how many indicators beyond the
            # threshold were found (capped at 1.0).
            if count >= spec.min_indicators:
                base_confidence = min(1.0, 0.5 + 0.1 * count)
            elif spec.name in pii_auto:
                # PII auto-classify even when keyword count is below threshold
                base_confidence = 0.85
                matched_indicators.append("pii:auto_classify")
                count = max(count, 1)
            elif spec.name in pii_boosts and count > 0:
                # At least one keyword hit plus PII boost can push it over
                base_confidence = min(
                    1.0, 0.4 + 0.1 * count + pii_boosts[spec.name],
                )
            else:
                continue  # not enough evidence

            # Apply PII boost to confidence when applicable
            if spec.name in pii_boosts:
                base_confidence = min(1.0, base_confidence + pii_boosts[spec.name])

            # Short-text penalty
            if short_text:
                base_confidence *= 0.5

            matches.append(
                CategoryMatch(
                    category=spec.name,
                    confidence=round(base_confidence, 4),
                    matched_indicators=matched_indicators,
                    indicator_count=count,
                )
            )

        # -- PII auto-classify: ensure categories appear even with 0 kw hits -
        for cat_name in pii_auto:
            if cat_name not in {m.category for m in matches}:
                spec = _CATEGORY_MAP.get(cat_name)
                if spec is None:
                    continue
                conf = 0.85
                if short_text:
                    conf *= 0.5
                matches.append(
                    CategoryMatch(
                        category=cat_name,
                        confidence=round(conf, 4),
                        matched_indicators=["pii:auto_classify"],
                        indicator_count=1,
                    )
                )

        # -- non-English with no matches -> general with metadata ------------
        if not matches and metadata.get("language_uncertain"):
            return ClassificationResult(
                categories=[
                    CategoryMatch(
                        category="general",
                        confidence=0.5 if not short_text else 0.25,
                        matched_indicators=[],
                        indicator_count=0,
                    )
                ],
                primary_category="general",
                risk_score=_GENERAL_RISK,
                metadata=metadata,
            )

        # -- fallback to general when nothing matched ------------------------
        if not matches:
            conf = 1.0 if not short_text else 0.5
            return ClassificationResult(
                categories=[
                    CategoryMatch(
                        category="general",
                        confidence=conf,
                        matched_indicators=[],
                        indicator_count=0,
                    )
                ],
                primary_category="general",
                risk_score=_GENERAL_RISK,
                metadata=metadata,
            )

        # -- determine primary category and risk score -----------------------
        # Sort by (risk_score DESC, confidence DESC) to pick highest-risk as
        # primary when there are ties in confidence.
        matches.sort(
            key=lambda m: (
                _CATEGORY_MAP[m.category].risk_score,
                m.confidence,
            ),
            reverse=True,
        )

        primary = matches[0].category
        risk = _CATEGORY_MAP[primary].risk_score

        # If multiple categories matched, boost risk slightly (capped at 1.0)
        if len(matches) > 1:
            risk = min(1.0, risk + 0.05 * (len(matches) - 1))

        metadata["total_categories_matched"] = len(matches)
        if short_text:
            metadata["short_text"] = True

        return ClassificationResult(
            categories=matches,
            primary_category=primary,
            risk_score=round(risk, 4),
            metadata=metadata,
        )
