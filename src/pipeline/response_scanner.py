"""
Response-side PII Scanner.

Scans LLM responses for NEW PII that wasn't in the original prompt.
This catches hallucinated PII — when the AI invents realistic-looking
personal data that could be a real person's information.

Uses the same regex fallback detector as the demo PII scanner.
Ignores known fake values from the substitution map.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.pipeline.pii_fallback import PIIFallbackDetector


@dataclass(slots=True)
class ResponsePIIEntity:
    """A PII entity found in the LLM response."""
    entity_type: str
    value: str
    start: int
    end: int
    is_known_fake: bool  # True if this was a fake we injected


@dataclass
class ResponseScanResult:
    """Result of scanning LLM response for PII."""
    entities_found: list[ResponsePIIEntity] = field(default_factory=list)
    new_pii_count: int = 0  # PII NOT in known fakes
    has_new_pii: bool = False
    severity: str = "none"  # "none", "low", "medium", "high"

    @property
    def clean(self) -> bool:
        return not self.has_new_pii


class ResponsePIIScanner:
    """
    Scans LLM response text for PII, distinguishing between
    known fakes (from our substitution) and new/hallucinated PII.
    """

    def __init__(self) -> None:
        self._detector = PIIFallbackDetector()

    def scan(
        self,
        response_text: str,
        known_fakes: set[str] | None = None,
        known_originals: set[str] | None = None,
    ) -> ResponseScanResult:
        """
        Scan response for PII.

        Parameters
        ----------
        response_text : str
            The LLM response text to scan.
        known_fakes : set[str] | None
            Fake values we injected (from SubstitutionMap).
            These are expected and not flagged.
        known_originals : set[str] | None
            Original PII values. If any appear in response,
            it means desubstitution leaked or LLM echoed real PII.

        Returns
        -------
        ResponseScanResult
        """
        if not response_text or not response_text.strip():
            return ResponseScanResult()

        known_fakes = known_fakes or set()
        known_originals = known_originals or set()

        # Detect all PII in response
        entities = self._detector.detect(response_text)

        result_entities: list[ResponsePIIEntity] = []
        new_count = 0

        for ent in entities:
            value = ent["redacted_text"]
            is_known_fake = value in known_fakes

            result_entities.append(ResponsePIIEntity(
                entity_type=ent["entity_type"],
                value=value,
                start=ent["start"],
                end=ent["end"],
                is_known_fake=is_known_fake,
            ))

            if not is_known_fake:
                new_count += 1

        # Check if original PII leaked into response
        original_leak = False
        for original in known_originals:
            if len(original) >= 3 and original.lower() in response_text.lower():
                original_leak = True
                break

        # Determine severity
        severity = "none"
        if original_leak:
            severity = "high"
        elif new_count > 3:
            severity = "medium"
        elif new_count > 0:
            severity = "low"

        return ResponseScanResult(
            entities_found=result_entities,
            new_pii_count=new_count,
            has_new_pii=new_count > 0 or original_leak,
            severity=severity,
        )
