"""Microsoft Presidio-based PII detection and redaction for AegisGate.

This module wraps the Presidio AnalyzerEngine and AnonymizerEngine behind an
async-friendly interface.  Synchronous Presidio calls are dispatched to a
background thread via ``asyncio.to_thread`` so the FastAPI event loop is never
blocked.

Custom recognizers cover secrets and infrastructure patterns that the default
Presidio model does not handle (AWS keys, GitHub tokens, database connection
strings, private keys, and internal/RFC-1918 IP addresses).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter
from typing import TYPE_CHECKING

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from src.models.schemas import PIIEntity, PIIScanResult

if TYPE_CHECKING:  # pragma: no cover
    pass

logger = logging.getLogger("aegisgate.pii_scanner")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_ACTIONS: frozenset[str] = frozenset({"log_only", "redact", "block"})

_HIGH_CONFIDENCE: float = 0.85
_MEDIUM_CONFIDENCE: float = 0.70

_CHUNK_SIZE: int = 50_000
_CHUNK_OVERLAP: int = 500  # overlap so entities at boundaries are not split

# Default Presidio entity list (built-in recognizers).
_DEFAULT_ENTITIES: list[str] = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "IBAN_CODE",
    "IP_ADDRESS",
    "CRYPTO",
    "US_BANK_NUMBER",
    "US_PASSPORT",
    "UK_NHS",
    "US_DRIVER_LICENSE",
    "US_ITIN",
    "NRP",
    "LOCATION",
    "DATE_TIME",
    "MEDICAL_LICENSE",
    "URL",
]

# Custom entity types added by AegisGate.
_CUSTOM_ENTITIES: list[str] = [
    "AWS_ACCESS_KEY",
    "AWS_SECRET_KEY",
    "GENERIC_API_KEY",
    "GITHUB_TOKEN",
    "DATABASE_CONNECTION_STRING",
    "PRIVATE_KEY",
    "INTERNAL_IP_ADDRESS",
]


# ---------------------------------------------------------------------------
# PIIScanner
# ---------------------------------------------------------------------------


class PIIScanner:
    """Async-capable PII scanner built on top of Microsoft Presidio.

    Parameters
    ----------
    score_threshold:
        Minimum confidence score for a result to be included.  Defaults to
        ``0.7`` (medium confidence).
    entities:
        Explicit list of entity types to detect.  When *None*, the union of
        the default Presidio entities and AegisGate custom entities is used.
    """

    # ---- construction --------------------------------------------------------

    def __init__(
        self,
        score_threshold: float = 0.7,
        entities: list[str] | None = None,
    ) -> None:
        self._score_threshold = max(0.0, min(score_threshold, 1.0))

        if entities is not None:
            self._entities = list(entities)
        else:
            self._entities = _DEFAULT_ENTITIES + _CUSTOM_ENTITIES

        self._analyzer: AnalyzerEngine = self._build_analyzer()
        self._anonymizer: AnonymizerEngine = AnonymizerEngine()

        logger.info(
            "PIIScanner initialised  threshold=%.2f  entities=%d",
            self._score_threshold,
            len(self._entities),
        )

    # ---- public async API ----------------------------------------------------

    async def scan(self, text: str, action: str = "log_only") -> PIIScanResult:
        """Scan *text* for PII and apply the requested action.

        Parameters
        ----------
        text:
            The input string to scan.  ``None``, empty, or whitespace-only
            values are treated as containing no PII.
        action:
            One of ``"log_only"``, ``"redact"``, or ``"block"``.  An invalid
            value is silently downgraded to ``"log_only"``.

        Returns
        -------
        PIIScanResult
            Structured result including detected entities, counts, the action
            that was taken, and (when applicable) redacted text.
        """

        # -- Normalise action --------------------------------------------------
        if action not in _VALID_ACTIONS:
            logger.warning(
                "Invalid PII action '%s' — falling back to 'log_only'", action
            )
            action = "log_only"

        # -- Handle edge cases -------------------------------------------------
        if text is None or not isinstance(text, str) or not text.strip():
            return PIIScanResult(
                has_pii=False,
                entities=[],
                action_taken="logged",
                redacted_text=text if isinstance(text, str) else "",
                entity_counts={},
            )

        # -- Run Presidio analysis in a worker thread --------------------------
        try:
            results: list[RecognizerResult] = await asyncio.to_thread(
                self._sync_analyze, text
            )
        except Exception:
            logger.exception("Presidio analysis failed — treating text as clean")
            return PIIScanResult(
                has_pii=False,
                entities=[],
                action_taken="logged",
                redacted_text=text,
                entity_counts={},
            )

        # -- Filter below threshold --------------------------------------------
        results = [r for r in results if r.score >= self._score_threshold]

        if not results:
            return PIIScanResult(
                has_pii=False,
                entities=[],
                action_taken="logged",
                redacted_text=text,
                entity_counts={},
            )

        # -- Build entity list and counts --------------------------------------
        entity_counts: dict[str, int] = dict(Counter(r.entity_type for r in results))

        pii_entities: list[PIIEntity] = []
        for r in results:
            matched_text = text[r.start : r.end]
            pii_entities.append(
                PIIEntity(
                    entity_type=r.entity_type,
                    start=r.start,
                    end=r.end,
                    score=round(r.score, 4),
                    redacted_text=matched_text,
                )
            )

        # -- Determine effective action based on confidence --------------------
        max_score = max(r.score for r in results)

        if max_score >= _HIGH_CONFIDENCE:
            # High confidence: honour the requested action as-is.
            effective_action = action
        elif max_score >= _MEDIUM_CONFIDENCE:
            # Medium confidence: honour the action but flag it.
            effective_action = action
            logger.info(
                "Medium-confidence PII detected (max score %.2f) — "
                "proceeding with action '%s' but flagging for review",
                max_score,
                action,
            )
        else:
            # Below medium threshold: always log only regardless of request.
            effective_action = "log_only"

        # -- Apply the action --------------------------------------------------
        action_taken: str
        redacted_text: str | None = None

        if effective_action == "block":
            action_taken = "blocked"
            redacted_text = None  # text withheld
        elif effective_action == "redact":
            try:
                redacted_text = self._redact_text(text, results)
            except Exception:
                logger.exception("Redaction failed — falling back to log_only")
                redacted_text = text
            action_taken = "redacted"
        else:
            # log_only
            action_taken = "logged"
            redacted_text = text

        return PIIScanResult(
            has_pii=True,
            entities=pii_entities,
            action_taken=action_taken,
            redacted_text=redacted_text,
            entity_counts=entity_counts,
        )

    # ---- engine construction -------------------------------------------------

    def _build_analyzer(self) -> AnalyzerEngine:
        """Build the Presidio ``AnalyzerEngine`` with spaCy NLP back-end.

        Tries ``en_core_web_lg`` first.  If that model is not installed the
        method falls back to ``en_core_web_sm``.  If neither is available the
        engine is created with Presidio's defaults (which may use a stanza or
        pattern-only approach).
        """

        custom_recognizers = self._create_custom_recognizers()

        # Try to instantiate with the large spaCy model.
        for model_name in ("en_core_web_lg", "en_core_web_sm"):
            try:
                from presidio_analyzer.nlp_engine import (
                    NlpEngineProvider,
                )

                nlp_configuration = {
                    "nlp_engine_name": "spacy",
                    "models": [
                        {"lang_code": "en", "model_name": model_name},
                    ],
                }
                nlp_engine = NlpEngineProvider(
                    nlp_configuration=nlp_configuration
                ).create_engine()

                engine = AnalyzerEngine(
                    nlp_engine=nlp_engine,
                    supported_languages=["en"],
                )

                # Register custom recognizers.
                for recognizer in custom_recognizers:
                    engine.registry.add_recognizer(recognizer)

                logger.info("Presidio AnalyzerEngine ready  model=%s", model_name)
                return engine

            except Exception:  # noqa: BLE001
                logger.warning(
                    "spaCy model '%s' not available — trying next option",
                    model_name,
                )

        # Last resort: let Presidio figure it out.
        logger.warning(
            "No preferred spaCy model found — using default Presidio NLP engine"
        )
        engine = AnalyzerEngine()
        for recognizer in custom_recognizers:
            engine.registry.add_recognizer(recognizer)
        return engine

    # ---- custom recognizers --------------------------------------------------

    def _create_custom_recognizers(self) -> list[PatternRecognizer]:
        """Return a list of ``PatternRecognizer`` instances for AegisGate's
        custom entity types (secrets, infrastructure, etc.)."""

        recognizers: list[PatternRecognizer] = []

        # -- AWS Access Key (starts with AKIA, 20 chars) -----------------------
        recognizers.append(
            PatternRecognizer(
                supported_entity="AWS_ACCESS_KEY",
                name="aws_access_key_recognizer",
                patterns=[
                    Pattern(
                        name="aws_access_key",
                        regex=r"\bAKIA[0-9A-Z]{16}\b",
                        score=0.95,
                    ),
                ],
                supported_language="en",
            )
        )

        # -- AWS Secret Key (40-char base64-ish after a known prefix) ----------
        recognizers.append(
            PatternRecognizer(
                supported_entity="AWS_SECRET_KEY",
                name="aws_secret_key_recognizer",
                patterns=[
                    Pattern(
                        name="aws_secret_key",
                        regex=r"(?i)(?:aws[_\-]?secret[_\-]?(?:access[_\-]?)?key\s*[:=]\s*)[A-Za-z0-9/+=]{40}",
                        score=0.90,
                    ),
                    Pattern(
                        name="aws_secret_key_standalone",
                        regex=r"\b[A-Za-z0-9/+=]{40}\b",
                        score=0.40,  # low score; needs context
                    ),
                ],
                supported_language="en",
            )
        )

        # -- Generic API Key (sk-, pk_live_, sk_live_ prefixes) ----------------
        recognizers.append(
            PatternRecognizer(
                supported_entity="GENERIC_API_KEY",
                name="generic_api_key_recognizer",
                patterns=[
                    Pattern(
                        name="sk_prefix_key",
                        regex=r"\bsk-[A-Za-z0-9_\-]{20,}\b",
                        score=0.90,
                    ),
                    Pattern(
                        name="pk_live_key",
                        regex=r"\bpk_live_[A-Za-z0-9_\-]{20,}\b",
                        score=0.90,
                    ),
                    Pattern(
                        name="sk_live_key",
                        regex=r"\bsk_live_[A-Za-z0-9_\-]{20,}\b",
                        score=0.90,
                    ),
                ],
                supported_language="en",
            )
        )

        # -- GitHub Token (ghp_, gho_, ghs_, ghr_, github_pat_) ---------------
        recognizers.append(
            PatternRecognizer(
                supported_entity="GITHUB_TOKEN",
                name="github_token_recognizer",
                patterns=[
                    Pattern(
                        name="github_classic_token",
                        regex=r"\bgh[pors]_[A-Za-z0-9_]{36,}\b",
                        score=0.95,
                    ),
                    Pattern(
                        name="github_fine_grained_pat",
                        regex=r"\bgithub_pat_[A-Za-z0-9_]{22,}\b",
                        score=0.95,
                    ),
                ],
                supported_language="en",
            )
        )

        # -- Database Connection String ----------------------------------------
        recognizers.append(
            PatternRecognizer(
                supported_entity="DATABASE_CONNECTION_STRING",
                name="database_connection_string_recognizer",
                patterns=[
                    Pattern(
                        name="db_connection_uri",
                        regex=r"\b(?:postgresql|mysql|mongodb|redis)://[^\s'\"]{8,}",
                        score=0.90,
                    ),
                ],
                supported_language="en",
            )
        )

        # -- Private Key (PEM header) ------------------------------------------
        recognizers.append(
            PatternRecognizer(
                supported_entity="PRIVATE_KEY",
                name="private_key_recognizer",
                patterns=[
                    Pattern(
                        name="pem_private_key",
                        regex=r"-----BEGIN\s(?:RSA\s|EC\s|DSA\s|OPENSSH\s)?PRIVATE\sKEY-----",
                        score=0.95,
                    ),
                ],
                supported_language="en",
            )
        )

        # -- Internal IP Address (RFC 1918) ------------------------------------
        recognizers.append(
            PatternRecognizer(
                supported_entity="INTERNAL_IP_ADDRESS",
                name="internal_ip_address_recognizer",
                patterns=[
                    Pattern(
                        name="ip_10_x",
                        regex=r"\b10(?:\.\d{1,3}){3}\b",
                        score=0.85,
                    ),
                    Pattern(
                        name="ip_172_16_31",
                        regex=r"\b172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}\b",
                        score=0.85,
                    ),
                    Pattern(
                        name="ip_192_168",
                        regex=r"\b192\.168(?:\.\d{1,3}){2}\b",
                        score=0.85,
                    ),
                ],
                supported_language="en",
            )
        )

        return recognizers

    # ---- synchronous analysis (run in worker thread) -------------------------

    def _sync_analyze(self, text: str) -> list[RecognizerResult]:
        """Run Presidio analysis synchronously.

        If *text* exceeds ``_CHUNK_SIZE`` characters it is split into
        overlapping chunks, each chunk is analysed independently, and the
        results are merged with corrected character offsets.  Duplicate
        detections in the overlap zone are deduplicated.
        """

        if len(text) <= _CHUNK_SIZE:
            return self._analyze_chunk(text, offset=0)

        # -- Chunked analysis --------------------------------------------------
        all_results: list[RecognizerResult] = []
        start = 0

        while start < len(text):
            end = min(start + _CHUNK_SIZE, len(text))
            chunk = text[start:end]

            chunk_results = self._analyze_chunk(chunk, offset=start)
            all_results.extend(chunk_results)

            # Advance by CHUNK_SIZE minus the overlap so boundaries are covered.
            start += _CHUNK_SIZE - _CHUNK_OVERLAP
            if start + _CHUNK_OVERLAP >= len(text):
                # Nothing left that isn't already covered.
                break

        # Deduplicate results that may have been found in overlap regions.
        return self._deduplicate_results(all_results)

    def _analyze_chunk(self, chunk: str, offset: int) -> list[RecognizerResult]:
        """Analyse a single chunk of text and shift offsets by *offset*."""

        try:
            results = self._analyzer.analyze(
                text=chunk,
                language="en",
                entities=self._entities,
                score_threshold=self._score_threshold,
            )
        except Exception:
            logger.exception("Presidio analyze() failed on chunk at offset %d", offset)
            return []

        # Adjust positions to absolute offsets within the full text.
        if offset > 0:
            adjusted: list[RecognizerResult] = []
            for r in results:
                adjusted.append(
                    RecognizerResult(
                        entity_type=r.entity_type,
                        start=r.start + offset,
                        end=r.end + offset,
                        score=r.score,
                    )
                )
            return adjusted

        return list(results)

    @staticmethod
    def _deduplicate_results(
        results: list[RecognizerResult],
    ) -> list[RecognizerResult]:
        """Remove duplicate or fully-overlapping results, keeping the higher
        scoring variant."""

        if not results:
            return results

        # Sort by start position, then by score descending.
        results.sort(key=lambda r: (r.start, -r.score))

        deduped: list[RecognizerResult] = []
        for result in results:
            is_duplicate = False
            for existing in deduped:
                # Same entity type and substantial overlap -> duplicate.
                if (
                    result.entity_type == existing.entity_type
                    and result.start >= existing.start
                    and result.end <= existing.end
                ):
                    is_duplicate = True
                    break
                # Exact same span with different entity type — keep both.
            if not is_duplicate:
                deduped.append(result)

        return deduped

    # ---- redaction -----------------------------------------------------------

    def _redact_text(
        self,
        text: str,
        results: list[RecognizerResult],
    ) -> str:
        """Replace detected entities with type-tagged numbered placeholders.

        Example output::

            John Smith -> [PERSON_1]
            john@example.com -> [EMAIL_ADDRESS_1]
            Another person -> [PERSON_2]

        The numbering is per entity type, starting at 1, assigned in order of
        appearance (earliest ``start`` position first).
        """

        if not results:
            return text

        # Sort results by start position so numbering reflects reading order.
        sorted_results = sorted(results, key=lambda r: r.start)

        # Track how many of each entity type we have seen so far.
        type_counter: dict[str, int] = {}

        # Build a mapping from each result to its placeholder label.
        placeholders: list[tuple[int, int, str]] = []
        for r in sorted_results:
            count = type_counter.get(r.entity_type, 0) + 1
            type_counter[r.entity_type] = count
            placeholder = f"[{r.entity_type}_{count}]"
            placeholders.append((r.start, r.end, placeholder))

        # Apply replacements from the end of the string backwards so that
        # earlier indices remain valid.
        redacted = text
        for start, end, placeholder in reversed(placeholders):
            redacted = redacted[:start] + placeholder + redacted[end:]

        return redacted

    # ---- helpers -------------------------------------------------------------

    @property
    def entities(self) -> list[str]:
        """Return the list of entity types this scanner detects."""
        return list(self._entities)

    @property
    def score_threshold(self) -> float:
        """Return the configured minimum confidence score."""
        return self._score_threshold

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"PIIScanner(score_threshold={self._score_threshold!r}, "
            f"entities={len(self._entities)})"
        )
