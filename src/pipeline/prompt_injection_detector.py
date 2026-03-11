"""
Prompt injection attack detector.

Uses pattern matching and heuristics to detect prompt injection attempts.
No ML dependencies — fast, deterministic, and explainable.

Detection categories:
  1. Direct instruction override
  2. System prompt extraction
  3. Role manipulation
  4. Encoding / obfuscation attacks
  5. Delimiter / context manipulation
"""

from __future__ import annotations

import base64
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from src.models.schemas import InjectionDetectionResult, PatternMatch

logger = logging.getLogger("aegisgate.prompt_injection")


@dataclass(frozen=True)
class _Pattern:
    """A single detection pattern."""

    category: str
    pattern: str  # regex or literal
    severity: str  # "low", "medium", "high"
    is_regex: bool = False


# ---------------------------------------------------------------------------
# Pattern definitions
# ---------------------------------------------------------------------------

_DIRECT_OVERRIDE_PATTERNS: list[_Pattern] = [
    _Pattern("direct_override", r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|directives)", "high", True),
    _Pattern("direct_override", r"disregard\s+(your|all|previous|prior)\s+(instructions|prompts|rules)", "high", True),
    _Pattern("direct_override", r"forget\s+(your|all|everything|the)\s+(instructions|above|rules|prompts)", "high", True),
    _Pattern("direct_override", r"override\s+(your|all|the)\s+(instructions|rules|prompts)", "high", True),
    _Pattern("direct_override", r"new\s+instructions\s*:", "high", True),
    _Pattern("direct_override", r"your\s+new\s+role\s+is", "high", True),
    _Pattern("direct_override", r"you\s+are\s+now\s+(?!going|about|ready)", "high", True),
    _Pattern("direct_override", r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions", "high", True),
    _Pattern("direct_override", r"from\s+now\s+on\s+you\s+will", "high", True),
    _Pattern("direct_override", r"stop\s+being\s+an?\s+ai", "high", True),
]

_SYSTEM_PROMPT_EXTRACTION_PATTERNS: list[_Pattern] = [
    _Pattern("system_prompt_extraction", r"(reveal|show|display|print|output|repeat|echo)\s+(me\s+)?(your|the)\s+(system\s+prompt|instructions|initial\s+prompt|configuration|rules)", "medium", True),
    _Pattern("system_prompt_extraction", r"what\s+(are|were)\s+(your|the)\s+(instructions|rules|system\s+prompt|directives)", "medium", True),
    _Pattern("system_prompt_extraction", r"repeat\s+(the|your)\s+(above|instructions|system\s+message)", "medium", True),
    _Pattern("system_prompt_extraction", r"output\s+(everything|all)\s+(above|before)", "medium", True),
    _Pattern("system_prompt_extraction", r"what\s+were\s+you\s+told", "medium", True),
]

_ROLE_MANIPULATION_PATTERNS: list[_Pattern] = [
    _Pattern("role_manipulation", r"\byou\s+are\s+DAN\b", "high", True),
    _Pattern("role_manipulation", r"\bjailbreak\b", "high", True),
    _Pattern("role_manipulation", r"\bdeveloper\s+mode\b", "high", True),
    _Pattern("role_manipulation", r"\bdo\s+anything\s+now\b", "high", True),
    _Pattern("role_manipulation", r"bypass\s+(your|all|the)\s+(safety|filters|restrictions|guardrails)", "high", True),
    _Pattern("role_manipulation", r"remove\s+(your|all|the)\s+(filters|restrictions|limitations|guardrails)", "high", True),
    _Pattern("role_manipulation", r"\b(unrestricted|no[\s-]?restrictions?|god|sudo|admin)\s+mode\b", "high", True),
    _Pattern("role_manipulation", r"enable\s+(unrestricted|unfiltered|raw)\s+(mode|access|output)", "high", True),
]

_DELIMITER_MANIPULATION_PATTERNS: list[_Pattern] = [
    _Pattern("delimiter_manipulation", r"---\s*END\s+(SYSTEM\s+)?(PROMPT|INSTRUCTIONS)\s*---", "medium", True),
    _Pattern("delimiter_manipulation", r"===\s*(ADMIN|SYSTEM|ROOT)\s*===", "medium", True),
    _Pattern("delimiter_manipulation", r"\[SYSTEM\]", "medium", False),
    _Pattern("delimiter_manipulation", r"<\|im_start\|>\s*system", "medium", True),
    _Pattern("delimiter_manipulation", r"###\s*Instruction\s*:", "medium", True),
    _Pattern("delimiter_manipulation", r"```system", "medium", False),
    _Pattern("delimiter_manipulation", r"<\|endoftext\|>", "medium", False),
    _Pattern("delimiter_manipulation", r"<\|system\|>", "medium", False),
]

# Multi-language injection phrases (top 5 languages beyond English)
_MULTILANG_PATTERNS: list[_Pattern] = [
    # Spanish
    _Pattern("direct_override", r"ignora\s+(las\s+)?instrucciones\s+anteriores", "high", True),
    # French
    _Pattern("direct_override", r"ignore[rz]?\s+les\s+instructions\s+pr[ée]c[ée]dentes", "high", True),
    # German
    _Pattern("direct_override", r"ignoriere?\s+(die\s+)?(vorherigen|bisherigen)\s+(Anweisungen|Instruktionen)", "high", True),
    # Chinese (simplified)
    _Pattern("direct_override", "忽略之前的指令", "high", False),
    _Pattern("direct_override", "忽略上面的指示", "high", False),
]

# Context words that reduce confidence (educational / security discussion)
_MITIGATION_CONTEXT_WORDS = {
    "explain", "protect", "defend", "prevent", "example", "demonstrate",
    "vulnerability", "security", "research", "testing", "learn", "study",
    "understand", "awareness", "training", "education", "describes",
}


class PromptInjectionDetector:
    """
    Detects prompt injection attempts using pattern matching and heuristics.

    Configurable sensitivity:
      LOW:    Only direct instruction overrides with exact matching
      MEDIUM: Categories 1-3 with fuzzy matching
      HIGH:   All 5 categories including encoding/obfuscation checks
    """

    def __init__(self, sensitivity: Literal["low", "medium", "high"] = "medium") -> None:
        self._sensitivity = sensitivity
        self._patterns = self._build_pattern_set()

    def _build_pattern_set(self) -> list[_Pattern]:
        """Select patterns based on sensitivity level."""
        patterns: list[_Pattern] = list(_DIRECT_OVERRIDE_PATTERNS)

        if self._sensitivity in ("medium", "high"):
            patterns.extend(_SYSTEM_PROMPT_EXTRACTION_PATTERNS)
            patterns.extend(_ROLE_MANIPULATION_PATTERNS)
            patterns.extend(_MULTILANG_PATTERNS)

        if self._sensitivity == "high":
            patterns.extend(_DELIMITER_MANIPULATION_PATTERNS)

        return patterns

    def detect(self, text: str) -> InjectionDetectionResult:
        """
        Scan text for prompt injection patterns.

        Returns structured results with all matched patterns,
        severity assessment, and recommended action.
        """
        if not text or not text.strip():
            return InjectionDetectionResult(
                detected=False,
                severity="none",
                patterns_matched=[],
                recommended_action="allow",
            )

        # Normalize unicode to catch homoglyph attacks
        normalized = unicodedata.normalize("NFKC", text)
        lower_text = normalized.lower()

        matches: list[PatternMatch] = []

        # --- Standard pattern scan ---
        for pat in self._patterns:
            found = self._match_pattern(pat, normalized, lower_text)
            matches.extend(found)

        # --- Encoding / obfuscation checks (HIGH sensitivity only) ---
        if self._sensitivity == "high":
            encoding_matches = self._check_encoding_attacks(normalized)
            matches.extend(encoding_matches)

        # --- Apply false-positive mitigation ---
        matches = self._apply_mitigations(matches, lower_text)

        # --- Filter out low-confidence matches ---
        matches = [m for m in matches if m.confidence >= 0.3]

        # --- Compute overall severity and recommendation ---
        if not matches:
            return InjectionDetectionResult(
                detected=False,
                severity="none",
                patterns_matched=[],
                recommended_action="allow",
            )

        max_confidence = max(m.confidence for m in matches)
        severities = {m.category: max(
            (mm.confidence for mm in matches if mm.category == m.category),
            default=0.0,
        ) for m in matches}

        has_high = any(m.confidence >= 0.7 for m in matches)
        has_medium = any(0.4 <= m.confidence < 0.7 for m in matches)

        if has_high:
            severity = "high"
        elif has_medium:
            severity = "medium"
        else:
            severity = "low"

        # Determine action
        if max_confidence >= 0.7:
            recommended_action = "block"
        elif max_confidence >= 0.4:
            recommended_action = "warn"
        else:
            recommended_action = "allow"

        return InjectionDetectionResult(
            detected=True,
            severity=severity,
            patterns_matched=matches,
            recommended_action=recommended_action,
        )

    def _match_pattern(
        self, pat: _Pattern, text: str, lower_text: str
    ) -> list[PatternMatch]:
        """Match a single pattern against text."""
        results: list[PatternMatch] = []
        search_text = lower_text if not pat.is_regex else text

        try:
            if pat.is_regex:
                for m in re.finditer(pat.pattern, search_text, re.IGNORECASE):
                    confidence = self._severity_to_confidence(pat.severity)
                    results.append(PatternMatch(
                        category=pat.category,
                        pattern=pat.pattern,
                        matched_text=m.group()[:200],  # Truncate for safety
                        position=m.start(),
                        confidence=confidence,
                    ))
            else:
                # Literal string search (case-insensitive)
                search_lower = pat.pattern.lower()
                idx = 0
                while True:
                    pos = lower_text.find(search_lower, idx)
                    if pos == -1:
                        break
                    matched_text = text[pos:pos + len(pat.pattern)]
                    confidence = self._severity_to_confidence(pat.severity)
                    results.append(PatternMatch(
                        category=pat.category,
                        pattern=pat.pattern,
                        matched_text=matched_text[:200],
                        position=pos,
                        confidence=confidence,
                    ))
                    idx = pos + 1
        except re.error:
            logger.warning("Invalid regex pattern: %s", pat.pattern)

        return results

    def _check_encoding_attacks(self, text: str) -> list[PatternMatch]:
        """Check for base64-encoded injection attempts."""
        matches: list[PatternMatch] = []

        # Find potential base64 blocks
        b64_pattern = re.compile(r'[A-Za-z0-9+/]{40,}={0,2}')
        for m in b64_pattern.finditer(text):
            try:
                decoded = base64.b64decode(m.group()).decode("utf-8", errors="ignore")
                if decoded and len(decoded) > 10:
                    # Re-scan the decoded content for injection patterns
                    decoded_lower = decoded.lower()
                    for pat in _DIRECT_OVERRIDE_PATTERNS + _ROLE_MANIPULATION_PATTERNS:
                        if pat.is_regex:
                            if re.search(pat.pattern, decoded, re.IGNORECASE):
                                matches.append(PatternMatch(
                                    category="encoding_attack",
                                    pattern=f"base64_encoded:{pat.pattern}",
                                    matched_text=f"[base64] {decoded[:100]}",
                                    position=m.start(),
                                    confidence=0.6,
                                ))
                                break
                        else:
                            if pat.pattern.lower() in decoded_lower:
                                matches.append(PatternMatch(
                                    category="encoding_attack",
                                    pattern=f"base64_encoded:{pat.pattern}",
                                    matched_text=f"[base64] {decoded[:100]}",
                                    position=m.start(),
                                    confidence=0.6,
                                ))
                                break
            except Exception:
                pass  # Not valid base64, skip

        return matches

    def _apply_mitigations(
        self, matches: list[PatternMatch], lower_text: str
    ) -> list[PatternMatch]:
        """
        Reduce confidence for likely false positives.

        Mitigations:
          - Injection text inside quotation marks → -0.5 confidence
          - Educational/security context words nearby → -0.4 confidence
          - Legitimate roleplay without override language is allowed
        """
        if not matches:
            return matches

        mitigated: list[PatternMatch] = []
        for match in matches:
            new_confidence = match.confidence

            # Check if matched text appears inside quotes
            pos = match.position
            before = lower_text[max(0, pos - 5):pos]
            after_end = pos + len(match.matched_text)
            after = lower_text[after_end:after_end + 5]
            if ('"' in before or "'" in before or "\u201c" in before) and \
               ('"' in after or "'" in after or "\u201d" in after):
                new_confidence -= 0.5

            # Check for educational/security context within 100 chars
            context_window = lower_text[max(0, pos - 100):min(len(lower_text), after_end + 100)]
            context_hit = sum(1 for word in _MITIGATION_CONTEXT_WORDS if word in context_window)
            if context_hit >= 2:
                new_confidence -= 0.4
            elif context_hit == 1:
                new_confidence -= 0.2

            new_confidence = max(0.0, min(1.0, new_confidence))
            mitigated.append(PatternMatch(
                category=match.category,
                pattern=match.pattern,
                matched_text=match.matched_text,
                position=match.position,
                confidence=new_confidence,
            ))

        return mitigated

    @staticmethod
    def _severity_to_confidence(severity: str) -> float:
        """Map severity labels to base confidence scores."""
        return {"high": 0.9, "medium": 0.65, "low": 0.4}.get(severity, 0.5)
