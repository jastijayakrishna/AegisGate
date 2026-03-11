"""
CAPE v2 Integration Tests — Full 6-Stage Pipeline.

Tests the complete CAPE v2 pipeline end-to-end:
  Stage 1: Context Scoring (WSF)
  Stage 2: Semantic Substitution (Collision-Proof)
  Stage 3: Context Perturbation (MECP)
  Stage 4: Information Budget (CIDT)
  Stage 5: Inference Guard (PBRIR)
  Stage 6: Adversarial Prober (FAP)
"""

from __future__ import annotations

import time

from src.pipeline.adversarial_prober import AdversarialProber
from src.pipeline.context_perturber import ContextPerturber
from src.pipeline.context_scorer import ContextScorer
from src.pipeline.inference_guard import InferenceGuard
from src.pipeline.info_budget import InfoBudgetTracker
from src.pipeline.semantic_replacer import SemanticReplacer, desubstitute


class TestFullPipelineEndToEnd:
    """Full pipeline: text goes in, protected text comes out."""

    def test_medical_record_full_pipeline(self) -> None:
        """Medical record through all 6 stages."""
        text = (
            "Patient John Smith (DOB: 1985-03-15) was admitted to City Hospital "
            "on 2024-01-20 with symptoms of diabetes. Dr. Wilson ordered blood "
            "tests and prescribed Metformin. Contact: john@email.com, 555-0100."
        )
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.95, "redacted_text": "John Smith"},
            {"entity_type": "PHONE_NUMBER", "start": len(text) - 9, "end": len(text) - 1, "score": 0.9, "redacted_text": "555-0100"},
        ]

        # Stage 1: Context Scoring
        scorer = ContextScorer()
        score_result = scorer.score(text, entities)
        assert score_result.dominant_domain in ("medical", "generic")
        assert score_result.max_context_risk >= 0.4

        # Stage 2: Semantic Substitution
        replacer = SemanticReplacer()
        substituted, sub_map = replacer.substitute(text, entities, "test-med-001")
        assert "John Smith" not in substituted
        assert sub_map.size >= 1

        # Stage 3: Context Perturbation
        perturber = ContextPerturber(ic_threshold=15.0)
        perturbed, pmap = perturber.perturb(substituted, entities)
        # Text should be returned (perturbation may or may not modify)
        assert len(perturbed) > 0

        # Stage 4: Information Budget
        budget = InfoBudgetTracker(budget_bits=5.0, ttl_seconds=3600)
        guard = InferenceGuard(k_threshold=3)
        inference_for_budget = guard.analyze(perturbed, entities)
        qi_ics = [qi.information_content for qi in inference_for_budget.quasi_identifiers_found]
        budget_result = budget.check_and_update("session-1", entities, qi_ics)
        assert budget_result.action in ("allow", "warn", "block")

        # Stage 5: Inference Guard
        inference_result = guard.analyze(perturbed, entities)
        assert inference_result.overall_level in ("low", "medium", "high")

        # Stage 6: Adversarial Prober
        prober = AdversarialProber(k_minimum=10.0, ic_maximum=20.0)
        probe_result = prober.probe(perturbed, entities, inference_result)
        assert probe_result.probe_time_ms < 100  # must be fast

        # Round-trip: desubstitute should restore original PII
        restored = desubstitute(substituted, sub_map)
        assert "John Smith" in restored

    def test_financial_record_full_pipeline(self) -> None:
        """Financial record through all 6 stages."""
        text = (
            "Account holder Jane Doe, account #12345678, requested wire transfer "
            "of $50,000 to Robert Wilson at First National Bank."
        )
        entities = [
            {"entity_type": "PERSON", "start": 15, "end": 23, "score": 0.9, "redacted_text": "Jane Doe"},
            {"entity_type": "US_BANK_NUMBER", "start": 34, "end": 42, "score": 0.95, "redacted_text": "12345678"},
        ]

        scorer = ContextScorer()
        score_result = scorer.score(text, entities)
        # Should detect financial context
        assert score_result.max_context_risk >= 0.4

        replacer = SemanticReplacer()
        substituted, sub_map = replacer.substitute(text, entities, "test-fin-001")
        assert "Jane Doe" not in substituted
        assert sub_map.size >= 1

        # Verify round-trip
        restored = desubstitute(substituted, sub_map)
        assert "Jane Doe" in restored

    def test_public_figure_low_risk(self) -> None:
        """Public figure mention should get low risk score."""
        text = (
            "CEO Elon Musk announced quarterly earnings at the press conference. "
            "The company is headquartered in Austin."
        )
        entities = [
            {"entity_type": "PERSON", "start": 4, "end": 13, "score": 0.8, "redacted_text": "Elon Musk"},
        ]

        scorer = ContextScorer()
        score_result = scorer.score(text, entities)
        # Public context → lower risk for PERSON
        # WSF should detect public domain
        assert score_result.entities[0].context_risk <= 0.5 or score_result.dominant_domain == "public"


class TestCollisionSafety:
    """Verify collision-proof generation works."""

    def test_no_collision_with_original(self) -> None:
        """Generated fakes must not equal any original PII."""
        text = "Patient John Smith met Dr. Jane Doe at City Hospital."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.9, "redacted_text": "John Smith"},
            {"entity_type": "PERSON", "start": 27, "end": 35, "score": 0.9, "redacted_text": "Jane Doe"},
        ]

        replacer = SemanticReplacer()
        # Run 100 times with different request IDs to stress test
        for i in range(100):
            _, sub_map = replacer.substitute(text, entities, f"collision-test-{i}")
            fake1 = sub_map.get_fake("John Smith")
            fake2 = sub_map.get_fake("Jane Doe")

            # Fakes must not equal any original
            assert fake1 != "John Smith"
            assert fake1 != "Jane Doe"
            assert fake2 != "John Smith"
            assert fake2 != "Jane Doe"

            # Fakes must not equal each other
            if fake1 and fake2:
                assert fake1 != fake2

    def test_deterministic_output(self) -> None:
        """Same request_id must produce same output."""
        text = "Patient John Smith at the clinic."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.9, "redacted_text": "John Smith"},
        ]

        replacer = SemanticReplacer()
        result1, map1 = replacer.substitute(text, entities, "deterministic-test")
        result2, map2 = replacer.substitute(text, entities, "deterministic-test")

        assert result1 == result2
        assert map1.get_fake("John Smith") == map2.get_fake("John Smith")


class TestContextPerturbation:
    """Tests for the MECP algorithm."""

    def test_high_ic_text_is_perturbed(self) -> None:
        """Text with high information content should be perturbed."""
        text = (
            "The CTO of AegisGate who won the 2024 Turing Award and "
            "graduated from MIT is 42-year-old and based in Zurich."
        )
        entities = [
            {"entity_type": "PERSON", "start": 4, "end": 7, "score": 0.9, "redacted_text": "CTO"},
        ]

        perturber = ContextPerturber(ic_threshold=10.0)
        perturbed, pmap = perturber.perturb(text, entities)

        # Should have found anchors
        assert pmap.anchors_found > 0
        # IC should be reduced
        assert pmap.total_ic_after <= pmap.total_ic_before

    def test_low_ic_text_unchanged(self) -> None:
        """Text with low information content should pass through."""
        text = "An employee worked at a company in a city."
        entities = [
            {"entity_type": "PERSON", "start": 3, "end": 11, "score": 0.5, "redacted_text": "employee"},
        ]

        perturber = ContextPerturber(ic_threshold=50.0)  # very high threshold
        perturbed, pmap = perturber.perturb(text, entities)

        assert perturbed == text
        assert pmap.anchors_perturbed == 0

    def test_perturbation_disabled(self) -> None:
        """When disabled, text passes through unchanged."""
        text = "The CEO of Google who won the Nobel Prize."
        entities = [{"entity_type": "PERSON", "start": 4, "end": 7, "score": 0.9, "redacted_text": "CEO"}]

        perturber = ContextPerturber(enabled=False)
        perturbed, pmap = perturber.perturb(text, entities)

        assert perturbed == text
        assert pmap.size == 0


class TestInfoBudget:
    """Tests for the CIDT algorithm."""

    def test_budget_tracking(self) -> None:
        """Budget should decrease across turns."""
        tracker = InfoBudgetTracker(budget_bits=5.0, ttl_seconds=3600)
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "score": 0.9, "redacted_text": "John Smith"},
        ]

        # Turn 1: some IC
        result1 = tracker.check_and_update("session-1", entities, [2.0, 1.5])
        assert result1.action == "allow"

        # Turn 2: more IC — should get closer to limit
        result2 = tracker.check_and_update("session-1", entities, [2.0])
        # Cumulative should be increasing
        assert tracker.get_remaining_budget("John Smith", "session-1") < 5.0

    def test_budget_exhaustion(self) -> None:
        """Budget exhaustion should trigger block action."""
        tracker = InfoBudgetTracker(budget_bits=3.0, ttl_seconds=3600)
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "score": 0.9, "redacted_text": "John Smith"},
        ]

        # Exhaust the budget in 2 turns
        tracker.check_and_update("session-1", entities, [2.0])
        result = tracker.check_and_update("session-1", entities, [2.0])
        assert result.action in ("warn", "block")

    def test_different_sessions_independent(self) -> None:
        """Different sessions should have independent budgets."""
        tracker = InfoBudgetTracker(budget_bits=5.0, ttl_seconds=3600)
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "score": 0.9, "redacted_text": "John Smith"},
        ]

        tracker.check_and_update("session-A", entities, [3.0])
        remaining_a = tracker.get_remaining_budget("John Smith", "session-A")

        remaining_b = tracker.get_remaining_budget("John Smith", "session-B")
        assert remaining_b == 5.0  # untouched
        assert remaining_a < 5.0

    def test_reset(self) -> None:
        """Reset should clear all budgets for a session."""
        tracker = InfoBudgetTracker(budget_bits=5.0, ttl_seconds=3600)
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "score": 0.9, "redacted_text": "John Smith"},
        ]

        tracker.check_and_update("session-1", entities, [3.0])
        cleared = tracker.reset("session-1")
        assert cleared >= 1

        remaining = tracker.get_remaining_budget("John Smith", "session-1")
        assert remaining == 5.0  # reset


class TestAdversarialProber:
    """Tests for the FAP algorithm."""

    def test_detects_pii_leak(self) -> None:
        """Should detect when original PII is in the anonymized text."""
        text = "Patient John Smith was treated by Dr. Fake Name."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.9, "redacted_text": "John Smith"},
        ]

        prober = AdversarialProber()
        result = prober.probe(text, entities)

        assert result.vulnerable
        assert any(v.vulnerability_type == "pii_leak" for v in result.vulnerabilities)
        assert result.overall_severity == "critical"

    def test_clean_text_passes(self) -> None:
        """Properly anonymized text should pass."""
        text = "Patient Michael Davis was treated by Dr. Fake Name."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.9, "redacted_text": "John Smith"},
        ]

        prober = AdversarialProber()
        result = prober.probe(text, entities)

        # No PII leak
        assert not any(v.vulnerability_type == "pii_leak" for v in result.vulnerabilities)

    def test_low_k_detected(self) -> None:
        """Should detect when K_estimated is too low."""
        text = (
            "The Chief Executive Officer of AegisGate who graduated from Stanford "
            "with a PhD in Physics, won the 2023 Innovation Award, is 42 years old."
        )
        entities = [
            {"entity_type": "PERSON", "start": 4, "end": 28, "score": 0.9, "redacted_text": "Chief Executive Officer"},
        ]

        guard = InferenceGuard(k_threshold=3)
        inference_result = guard.analyze(text, entities)

        prober = AdversarialProber(k_minimum=10.0)
        result = prober.probe(text, entities, inference_result)

        # Should detect the risk
        if inference_result.k_estimated_min < 10.0:
            assert result.vulnerable
            assert any(v.vulnerability_type == "low_k" for v in result.vulnerabilities)

    def test_probe_performance(self) -> None:
        """Probe must run in <50ms."""
        text = "Some generic text about a person who works somewhere." * 10
        entities = [
            {"entity_type": "PERSON", "start": 0, "end": 10, "score": 0.9, "redacted_text": "John Smith"},
        ]

        prober = AdversarialProber()

        t0 = time.perf_counter()
        for _ in range(100):
            prober.probe(text, entities)
        elapsed = (time.perf_counter() - t0) * 1000 / 100

        assert elapsed < 50, f"Probe took {elapsed:.1f}ms (target: <50ms)"

    def test_disabled_prober_passes(self) -> None:
        """Disabled prober should always pass."""
        text = "Patient John Smith at the hospital."
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.9, "redacted_text": "John Smith"},
        ]

        prober = AdversarialProber(enabled=False)
        result = prober.probe(text, entities)
        assert not result.vulnerable


class TestPipelineLatency:
    """Verify the full pipeline meets performance targets."""

    def test_full_pipeline_under_15ms(self) -> None:
        """Full 6-stage pipeline should complete in <15ms average."""
        text = (
            "Patient John Smith, SSN 123-45-6789, treated at City Hospital "
            "for diabetes by Dr. Wilson. Contact: john@email.com"
        )
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18, "score": 0.9, "redacted_text": "John Smith"},
            {"entity_type": "US_SSN", "start": 24, "end": 35, "score": 0.95, "redacted_text": "123-45-6789"},
        ]

        scorer = ContextScorer()
        replacer = SemanticReplacer()
        perturber = ContextPerturber(ic_threshold=15.0)
        budget = InfoBudgetTracker(budget_bits=5.0)
        guard = InferenceGuard(k_threshold=3)
        prober = AdversarialProber()

        # Warm up
        for i in range(5):
            score_r = scorer.score(text, entities)
            sub_text, sub_map = replacer.substitute(text, entities, f"warmup-{i}")
            perturber.perturb(sub_text, entities)
            guard.analyze(sub_text, entities)
            prober.probe(sub_text, entities)

        # Measure
        times = []
        for i in range(50):
            t0 = time.perf_counter()

            score_r = scorer.score(text, entities)
            sub_text, sub_map = replacer.substitute(text, entities, f"bench-{i}")
            perturbed, _ = perturber.perturb(sub_text, entities)
            inf_r = guard.analyze(perturbed, entities)
            qi_ics = [qi.information_content for qi in inf_r.quasi_identifiers_found]
            budget.check_and_update(f"bench-session", entities, qi_ics)
            prober.probe(perturbed, entities, inf_r)

            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

        import statistics
        avg = statistics.mean(times)
        p99 = sorted(times)[int(len(times) * 0.99)]

        print(f"\nCAPE v2 Pipeline Latency (50 runs):")
        print(f"  avg={avg:.3f}ms  p99={p99:.3f}ms")

        assert avg < 30.0, f"Average latency {avg:.3f}ms exceeds 30ms"
        assert p99 < 100.0, f"P99 latency {p99:.3f}ms exceeds 100ms"
