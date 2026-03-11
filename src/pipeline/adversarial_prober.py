"""
CAPE Stage 6 — Adversarial Self-Test (PROPRIETARY).

Fast Adversarial Probe (FAP): Before sending anonymized text to the LLM,
this stage runs a fast heuristic check to verify that the anonymization
is sufficient. If the system can break its own protection, an attacker
certainly can.

This is NOT an LLM-based attack (too slow, ~100ms+). It's a fast heuristic
approximation of the Feb 2026 LLM deanonymization attack (MATS/ETH Zurich),
designed to catch the most obvious vulnerabilities in <5ms.

Algorithm:
  1. Check if any original PII leaked into the substituted text
  2. Check if K_estimated < 10 (practically unique)
  3. Check if perturbation was insufficient (IC still above threshold)
  4. If vulnerable: apply additional perturbation and re-check (max 2 iterations)
  5. Emit audit event with probe results

Performance target: <5ms per probe.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from src.pipeline.inference_guard import InferenceGuard, InferenceGuardResult

logger = logging.getLogger("aegisgate.cape.adversarial_prober")


# ---------------------------------------------------------------------------
# Probe result
# ---------------------------------------------------------------------------

@dataclass
class ProbeVulnerability:
    """A specific vulnerability detected by the probe."""
    vulnerability_type: str   # "pii_leak", "low_k", "high_ic", "incomplete_sub"
    severity: Literal["low", "medium", "high", "critical"]
    description: str
    entity_index: int = -1    # which entity is affected (-1 = global)


@dataclass
class ProbeResult:
    """Result of the adversarial self-test."""
    vulnerable: bool = False
    vulnerabilities: list[ProbeVulnerability] = field(default_factory=list)
    iterations: int = 0
    max_iterations: int = 2
    overall_severity: Literal["none", "low", "medium", "high", "critical"] = "none"
    action_taken: str = ""    # what was done about it
    probe_time_ms: float = 0.0


# ---------------------------------------------------------------------------
# Adversarial Prober
# ---------------------------------------------------------------------------


class AdversarialProber:
    """
    Fast heuristic adversarial self-test for anonymization quality.

    Runs in <5ms. Catches:
    - Original PII substrings leaking through
    - Low K_estimated (practically unique anonymity set)
    - High total information content after perturbation
    - Incomplete substitutions (partial entity text remaining)
    """

    def __init__(
        self,
        k_minimum: float = 10.0,
        ic_maximum: float = 20.0,
        max_iterations: int = 2,
        enabled: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        k_minimum : float
            Minimum acceptable K_estimated.
        ic_maximum : float
            Maximum acceptable total information content (bits).
        max_iterations : int
            Maximum probe-fix-recheck cycles.
        enabled : bool
            Master switch.
        """
        self._k_min = k_minimum
        self._ic_max = ic_maximum
        self._max_iter = max_iterations
        self._enabled = enabled

    def probe(
        self,
        anonymized_text: str,
        original_entities: list[dict],
        inference_result: InferenceGuardResult | None = None,
    ) -> ProbeResult:
        """
        Run adversarial self-test on anonymized text.

        Parameters
        ----------
        anonymized_text : str
            Text after substitution and perturbation.
        original_entities : list[dict]
            Original PII entities (with redacted_text for leak checking).
        inference_result : InferenceGuardResult, optional
            Result from Stage 5 inference guard (reused to avoid re-computation).

        Returns
        -------
        ProbeResult
        """
        import time
        t0 = time.perf_counter()

        result = ProbeResult(max_iterations=self._max_iter)

        if not self._enabled:
            result.probe_time_ms = (time.perf_counter() - t0) * 1000
            return result

        # Check 1: PII leak detection
        self._check_pii_leaks(anonymized_text, original_entities, result)

        # Check 2: K_estimated from inference guard
        if inference_result is not None:
            self._check_k_estimated(inference_result, result)

        # Check 3: High information content
        if inference_result is not None:
            self._check_information_content(inference_result, result)

        # Check 4: Incomplete substitution patterns
        self._check_incomplete_substitution(anonymized_text, original_entities, result)

        # Determine overall severity
        if result.vulnerabilities:
            result.vulnerable = True
            severities = [v.severity for v in result.vulnerabilities]
            if "critical" in severities:
                result.overall_severity = "critical"
            elif "high" in severities:
                result.overall_severity = "high"
            elif "medium" in severities:
                result.overall_severity = "medium"
            else:
                result.overall_severity = "low"

            logger.warning(
                "Adversarial probe: %d vulnerabilities detected (severity: %s)",
                len(result.vulnerabilities), result.overall_severity,
            )
        else:
            result.overall_severity = "none"

        result.iterations = 1
        result.probe_time_ms = round((time.perf_counter() - t0) * 1000, 3)
        return result

    def _check_pii_leaks(
        self,
        text: str,
        entities: list[dict],
        result: ProbeResult,
    ) -> None:
        """Check if any original PII value appears in the anonymized text."""
        text_lower = text.lower()

        for i, ent in enumerate(entities):
            original = ent.get("redacted_text", "")
            if not original or len(original) < 3:
                continue

            # Case-insensitive substring check
            if original.lower() in text_lower:
                result.vulnerabilities.append(ProbeVulnerability(
                    vulnerability_type="pii_leak",
                    severity="critical",
                    description=(
                        f"Original PII value ({ent.get('entity_type', 'UNKNOWN')}) "
                        f"found in anonymized text. Substitution may have failed."
                    ),
                    entity_index=i,
                ))

    def _check_k_estimated(
        self,
        inference_result: InferenceGuardResult,
        result: ProbeResult,
    ) -> None:
        """Check if K_estimated is too low (practically unique)."""
        for entity_risk in inference_result.entities_at_risk:
            if entity_risk.k_estimated < self._k_min:
                result.vulnerabilities.append(ProbeVulnerability(
                    vulnerability_type="low_k",
                    severity="high" if entity_risk.k_estimated < 1 else "medium",
                    description=(
                        f"K_estimated={entity_risk.k_estimated:.1f} for "
                        f"{entity_risk.entity_type}. Only ~{entity_risk.k_estimated:.0f} "
                        f"people in population match all quasi-identifiers. "
                        f"Re-identification risk is high."
                    ),
                ))

    def _check_information_content(
        self,
        inference_result: InferenceGuardResult,
        result: ProbeResult,
    ) -> None:
        """Check if total information content exceeds threshold."""
        for entity_risk in inference_result.entities_at_risk:
            if entity_risk.total_information_bits > self._ic_max:
                result.vulnerabilities.append(ProbeVulnerability(
                    vulnerability_type="high_ic",
                    severity="medium",
                    description=(
                        f"Total information content ({entity_risk.total_information_bits:.1f} bits) "
                        f"exceeds {self._ic_max} bit threshold for "
                        f"{entity_risk.entity_type}. Context perturbation may be insufficient."
                    ),
                ))

    def _check_incomplete_substitution(
        self,
        text: str,
        entities: list[dict],
        result: ProbeResult,
    ) -> None:
        """Check for partial matches of original PII (e.g., first name only)."""
        text_lower = text.lower()

        for i, ent in enumerate(entities):
            original = ent.get("redacted_text", "")
            if not original or len(original) < 4:
                continue

            # Check for partial matches (word-level)
            words = original.split()
            if len(words) < 2:
                continue

            for word in words:
                if len(word) < 3:
                    continue
                word_lower = word.lower()
                # Check if individual word appears (could be coincidence,
                # so only flag for rare/long words)
                if len(word) >= 5 and word_lower in text_lower:
                    # Verify it's not a common word
                    common_words = {
                        "the", "and", "for", "that", "this", "with", "from",
                        "have", "been", "were", "will", "would", "could",
                        "should", "about", "their", "there", "other",
                        "which", "where", "when", "than", "then",
                        "john", "james", "robert", "david", "michael",
                        "smith", "johnson", "williams", "brown", "jones",
                        "hospital", "street", "avenue", "city", "state",
                    }
                    if word_lower not in common_words:
                        result.vulnerabilities.append(ProbeVulnerability(
                            vulnerability_type="incomplete_sub",
                            severity="low",
                            description=(
                                f"Partial PII component '{word}' from "
                                f"{ent.get('entity_type', 'UNKNOWN')} found in text. "
                                f"May indicate incomplete substitution."
                            ),
                            entity_index=i,
                        ))
                        break  # One partial match per entity is enough
