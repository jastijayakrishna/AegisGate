"""
Demo API router — interactive privacy pipeline demonstration.

Provides endpoints for the demo web UI to visualize the CAPE pipeline:
- POST /api/demo/analyze — Run full pipeline on user input
- GET /api/demo/examples — Preset example prompts

No authentication required (demo mode).
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from src.pipeline.pii_fallback import PIIFallbackDetector
from src.pipeline.task_analyzer import TaskAnalyzer
from src.pipeline.stripper import PIIStripper
from src.pipeline.response_scanner import ResponsePIIScanner

logger = logging.getLogger("aegisgate.demo")

router = APIRouter(prefix="/api/demo", tags=["demo"])


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    prompt: str
    forward_to_llm: bool = False


class EntityDetected(BaseModel):
    type: str
    value: str
    action: str  # "stripped", "masked", "blocked"
    replacement: str | None = None
    start: int
    end: int


class TaskAnalysisResponse(BaseModel):
    task_type: str
    pii_action: str
    reason: str
    confidence: float


class RiskAnalysisResponse(BaseModel):
    residual_risk: str
    k_estimated: float | None = None
    quasi_identifiers: int = 0
    cape_stages_applied: list[str]


class ResponsePIICheck(BaseModel):
    clean: bool
    new_pii_count: int
    severity: str


class AnalyzeResponse(BaseModel):
    original: str
    task_analysis: TaskAnalysisResponse
    entities_detected: list[EntityDetected]
    transformed: str
    risk_analysis: RiskAnalysisResponse
    llm_response: str | None = None
    response_pii_check: ResponsePIICheck | None = None
    processing_time_ms: float


class ExamplePrompt(BaseModel):
    name: str
    category: str
    expected_action: str
    prompt: str
    description: str


# ---------------------------------------------------------------------------
# Singleton instances (lightweight, no external deps)
# ---------------------------------------------------------------------------

_pii_detector = PIIFallbackDetector()
_task_analyzer = TaskAnalyzer()
_stripper = PIIStripper()
_response_scanner = ResponsePIIScanner()


# ---------------------------------------------------------------------------
# Helper: run CAPE pipeline stages on masked text
# ---------------------------------------------------------------------------

def _run_cape_stages(
    text: str,
    entities: list[dict[str, Any]],
    request_id: str,
) -> tuple[str, list[str], dict[str, Any]]:
    """
    Run available CAPE v2 stages on text.

    Returns (processed_text, stages_applied, risk_details).
    Gracefully handles missing dependencies.
    """
    stages_applied: list[str] = []
    risk_details: dict[str, Any] = {}
    current_text = text

    # Stage 1: Context Scoring
    try:
        from src.pipeline.context_scorer import ContextScorer
        scorer = ContextScorer()
        score_result = scorer.score(current_text, entities)
        stages_applied.append("context_scoring")
        risk_details["dominant_domain"] = score_result.dominant_domain
        risk_details["max_context_risk"] = score_result.max_context_risk
    except Exception as exc:
        logger.debug("Context scorer unavailable: %s", exc)

    # Stage 3: Context Perturbation
    try:
        from src.pipeline.context_perturber import ContextPerturber
        perturber = ContextPerturber(ic_threshold=15.0, enabled=True)
        current_text, pmap = perturber.perturb(current_text, entities)
        if pmap.anchors_perturbed > 0:
            stages_applied.append("context_perturbation")
            risk_details["anchors_perturbed"] = pmap.anchors_perturbed
            risk_details["ic_reduction"] = round(
                pmap.total_ic_before - pmap.total_ic_after, 2
            )
    except Exception as exc:
        logger.debug("Context perturber unavailable: %s", exc)

    # Stage 5: Inference Guard
    try:
        from src.pipeline.inference_guard import InferenceGuard
        guard = InferenceGuard(k_threshold=3)
        inference_result = guard.analyze(current_text, entities)
        stages_applied.append("inference_guard")
        risk_details["k_estimated"] = inference_result.k_estimated_min
        risk_details["quasi_identifiers"] = len(
            inference_result.quasi_identifiers_found
        )
        risk_details["inference_risk_level"] = inference_result.overall_level

        # Stage 6: Adversarial Probe
        try:
            from src.pipeline.adversarial_prober import AdversarialProber
            prober = AdversarialProber(
                k_minimum=10.0, ic_maximum=20.0,
                max_iterations=2, enabled=True,
            )
            probe_result = prober.probe(
                current_text, entities, inference_result
            )
            stages_applied.append("adversarial_probe")
            risk_details["probe_vulnerable"] = probe_result.vulnerable
            risk_details["probe_severity"] = probe_result.overall_severity
        except Exception as exc:
            logger.debug("Adversarial prober unavailable: %s", exc)

    except Exception as exc:
        logger.debug("Inference guard unavailable: %s", exc)

    return current_text, stages_applied, risk_details


# ---------------------------------------------------------------------------
# POST /api/demo/analyze
# ---------------------------------------------------------------------------

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_prompt(req: AnalyzeRequest) -> AnalyzeResponse:
    """
    Run the full AegisGate privacy pipeline on user input.

    Returns the original text, task analysis, detected entities,
    transformed text, and risk analysis — all in one response.
    """
    t0 = time.perf_counter()
    request_id = str(uuid.uuid4())

    original = req.prompt

    # Step 1: Detect PII
    raw_entities = _pii_detector.detect(original)
    pii_types = list({e["entity_type"] for e in raw_entities})

    # Step 2: Analyze task intent
    task = _task_analyzer.analyze(original, pii_types)

    # Step 3: Apply action based on task analysis
    entities_detected: list[EntityDetected] = []
    transformed = original
    cape_stages: list[str] = []
    risk_details: dict[str, Any] = {}

    if task.pii_action == "block":
        # Block: don't transform, just report
        for ent in raw_entities:
            entities_detected.append(EntityDetected(
                type=ent["entity_type"],
                value=ent["redacted_text"],
                action="blocked",
                start=ent["start"],
                end=ent["end"],
            ))
        transformed = "[BLOCKED] Request contains credentials or secrets."
        cape_stages = ["blocked"]

    elif task.pii_action == "strip" and raw_entities:
        # Strip: remove PII entirely
        strip_result = _stripper.strip(original, raw_entities)
        transformed = strip_result.text
        for se in strip_result.entities_stripped:
            entities_detected.append(EntityDetected(
                type=se.entity_type,
                value=se.original_value,
                action="stripped",
                replacement=se.replacement,
                start=se.start,
                end=se.end,
            ))

        # Run CAPE stages on stripped text
        transformed, cape_stages, risk_details = _run_cape_stages(
            transformed, raw_entities, request_id
        )
        cape_stages.insert(0, "pii_stripping")

    elif task.pii_action == "mask" and raw_entities:
        # Mask: semantic replacement
        try:
            from src.pipeline.semantic_replacer import SemanticReplacer
            replacer = SemanticReplacer()
            transformed, sub_map = replacer.substitute(
                original, raw_entities, request_id
            )

            for ent in raw_entities:
                orig_value = ent["redacted_text"]
                fake_value = sub_map.get_fake(orig_value)
                entities_detected.append(EntityDetected(
                    type=ent["entity_type"],
                    value=orig_value,
                    action="masked",
                    replacement=fake_value or "[masked]",
                    start=ent["start"],
                    end=ent["end"],
                ))

            # Run CAPE stages on masked text
            transformed, cape_stages, risk_details = _run_cape_stages(
                transformed, raw_entities, request_id
            )
            cape_stages.insert(0, "semantic_substitution")

        except Exception as exc:
            logger.warning("Semantic replacer failed, falling back to strip: %s", exc)
            strip_result = _stripper.strip(original, raw_entities)
            transformed = strip_result.text
            for se in strip_result.entities_stripped:
                entities_detected.append(EntityDetected(
                    type=se.entity_type,
                    value=se.original_value,
                    action="stripped",
                    replacement=se.replacement,
                    start=se.start,
                    end=se.end,
                ))
            cape_stages = ["pii_stripping_fallback"]
    else:
        # No PII detected
        cape_stages = ["passthrough"]

    # Determine residual risk
    residual_risk = "none"
    if task.pii_action == "block":
        residual_risk = "blocked"
    elif risk_details.get("inference_risk_level") == "high":
        residual_risk = "medium"
    elif risk_details.get("probe_vulnerable"):
        residual_risk = "medium"
    elif raw_entities:
        residual_risk = "low"

    elapsed_ms = (time.perf_counter() - t0) * 1000

    return AnalyzeResponse(
        original=original,
        task_analysis=TaskAnalysisResponse(
            task_type=task.task_type,
            pii_action=task.pii_action,
            reason=task.reason,
            confidence=task.confidence,
        ),
        entities_detected=entities_detected,
        transformed=transformed,
        risk_analysis=RiskAnalysisResponse(
            residual_risk=residual_risk,
            k_estimated=risk_details.get("k_estimated"),
            quasi_identifiers=risk_details.get("quasi_identifiers", 0),
            cape_stages_applied=cape_stages,
        ),
        llm_response=None,
        response_pii_check=None,
        processing_time_ms=round(elapsed_ms, 2),
    )


# ---------------------------------------------------------------------------
# GET /api/demo/examples
# ---------------------------------------------------------------------------

_EXAMPLES: list[ExamplePrompt] = [
    ExamplePrompt(
        name="Medical Summary",
        category="medical",
        expected_action="strip",
        prompt=(
            "Patient John Smith, age 45, SSN 123-45-6789, was diagnosed with "
            "Type 2 diabetes on 03/15/2024. His email is john.smith@hospital.org. "
            "Summarize the recommended treatment options."
        ),
        description="PII is stripped because summarization doesn't need real identities.",
    ),
    ExamplePrompt(
        name="Financial Analysis",
        category="financial",
        expected_action="strip",
        prompt=(
            "Our Q3 revenue was $4.2M. CEO Jane Doe (jane.doe@techcorp.com, "
            "phone 555-123-4567) approved the budget. Her salary is $450K. "
            "Analyze the company's financial health."
        ),
        description="Names and contact info stripped. Financial figures preserved for analysis.",
    ),
    ExamplePrompt(
        name="HR Recommendation Letter",
        category="hr",
        expected_action="mask",
        prompt=(
            "Write a recommendation letter for John Smith, age 32, who worked "
            "as Senior Engineer at TechCorp for 5 years. His employee ID is "
            "EMP-2024-4521 and email is john.smith@techcorp.com."
        ),
        description="Names masked with realistic fakes because the letter needs entity placeholders.",
    ),
    ExamplePrompt(
        name="Code with Credentials",
        category="credentials",
        expected_action="block",
        prompt=(
            "Review this database connection code:\n"
            "db_url = postgres://admin:s3cret_p4ss@db.internal.company.com:5432/production\n"
            "api_key = sk-proj-abc123def456ghi789jkl012mno345pqr678\n"
            "password = MyS3cureP@ssw0rd!"
        ),
        description="BLOCKED: Credentials and secrets detected. Never sent to external AI.",
    ),
    ExamplePrompt(
        name="Translation Request",
        category="medical",
        expected_action="strip",
        prompt=(
            "Translate to Spanish: Dr. Sarah Johnson from MIT diagnosed "
            "patient Bob Lee, age 67, with pneumonia on 03/15/2024. "
            "His SSN is 456-78-9012 and phone is 555-987-6543."
        ),
        description="All PII stripped. Translation preserves meaning without real identities.",
    ),
]


@router.get("/examples", response_model=list[ExamplePrompt])
async def get_examples() -> list[ExamplePrompt]:
    """Return preset example prompts for the demo UI."""
    return _EXAMPLES
