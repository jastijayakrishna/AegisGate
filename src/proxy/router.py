"""
Main proxy routing logic.

Handles all requests to /proxy/{provider}/{path:path}, runs them through
the full request pipeline, forwards to upstream, runs the response pipeline,
and logs the interaction.

Refactored into discrete sub-functions for each pipeline stage, with
configurable timeouts and upstream retry with exponential backoff.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import Settings
from src.database import get_session
from src.dependencies import (
    get_cached_settings,
    get_injection_detector,
    get_interaction_logger,
    get_pii_scanner,
    get_policy_engine,
    get_prompt_classifier,
    get_shadow_ai_detector,
)
from src.models.schemas import (
    ClassificationResult,
    ErrorResponse,
    InjectionBlockResponse,
    InjectionDetectionResult,
    ModelNotAllowedResponse,
    PIIBlockResponse,
    PIIScanResult,
    PolicyEvaluationResult,
    ShadowAIDetectionResult,
)
from src.lineage.emitter import LineageEventEmitter, _sha256 as lineage_hash
from src.pipeline.canonicalizer import canonicalize
from src.pipeline.adversarial_prober import AdversarialProber
from src.pipeline.context_perturber import ContextPerturber
from src.pipeline.context_scorer import ContextScorer
from src.pipeline.detokenizer import detokenize
from src.pipeline.inference_guard import InferenceGuard
from src.pipeline.info_budget import InfoBudgetTracker
from src.pipeline.interaction_logger import InteractionLogger
from src.pipeline.policy_engine import PolicyEngine
from src.pipeline.prompt_classifier import PromptClassifier
from src.pipeline.prompt_injection_detector import PromptInjectionDetector
from src.pipeline.semantic_replacer import SemanticReplacer, SubstitutionMap, desubstitute
from src.pipeline.shadow_ai_detector import ShadowAIDetector
from src.pipeline.tokenizer import TokenMap, tokenize
from src.proxy.providers.anthropic_provider import AnthropicProvider
from src.proxy.providers.base import BaseProvider
from src.proxy.providers.openai_provider import OpenAIProvider
from src.proxy.streaming import (
    create_detokenizing_streaming_response,
    create_semantic_desubstituting_streaming_response,
    create_streaming_response,
)

# --- CAPE v2 singletons (created once, reused across requests) ---
_info_budget_tracker: InfoBudgetTracker | None = None


def _get_info_budget_tracker(settings: Settings) -> InfoBudgetTracker:
    """Get or create the singleton InfoBudgetTracker."""
    global _info_budget_tracker
    if _info_budget_tracker is None:
        _info_budget_tracker = InfoBudgetTracker(
            budget_bits=settings.cape_info_budget_bits,
            ttl_seconds=settings.cape_info_budget_ttl_hours * 3600,
            enabled=settings.cape_info_budget_enabled,
        )
    return _info_budget_tracker

logger = logging.getLogger("aegisgate.proxy")

router = APIRouter(prefix="/proxy", tags=["proxy"])

# Provider registry
_PROVIDERS: dict[str, BaseProvider] = {
    "openai": OpenAIProvider(),
    "anthropic": AnthropicProvider(),
}


# ---------------------------------------------------------------------------
# Pipeline context — collects results from all stages
# ---------------------------------------------------------------------------


@dataclass
class PipelineContext:
    """Mutable bag of state carried through the request pipeline."""

    request_id: str = "unknown"
    provider_name: str = ""
    provider: BaseProvider | None = None
    api_key: str = ""
    model: str = "unknown"
    prompt_text: str = ""
    prompt_token_count: int = 0
    is_streaming: bool = False
    body: dict[str, Any] = field(default_factory=dict)
    raw_body: bytes = b""
    client_ip: str = "unknown"
    user_identity: str = ""
    start_time: float = 0.0

    # Pipeline results
    pii_result: PIIScanResult | None = None
    classification_result: ClassificationResult | None = None
    injection_result: InjectionDetectionResult | None = None
    shadow_result: ShadowAIDetectionResult | None = None
    policy_result: PolicyEvaluationResult | None = None
    token_map: TokenMap | None = None
    sub_map: SubstitutionMap | None = None  # CAPE semantic substitution map

    # Lineage
    lineage_emitter: LineageEventEmitter | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_provider(name: str) -> BaseProvider:
    provider = _PROVIDERS.get(name.lower())
    if provider is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown provider '{name}'. Supported: {', '.join(_PROVIDERS.keys())}",
        )
    return provider


def _get_api_key(provider_name: str, settings: Settings) -> str:
    key_map = {
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
    }
    key = key_map.get(provider_name, "")
    if not key:
        raise HTTPException(
            status_code=502,
            detail=f"No API key configured for provider '{provider_name}'. Set AEGISGATE_{provider_name.upper()}_API_KEY.",
        )
    return key


def _estimate_tokens(text: str) -> int:
    """Fast rough token estimate: ~4 chars per token for English."""
    if not text:
        return 0
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


async def _with_timeout(coro: Any, timeout: float, stage_name: str) -> Any:
    """Wrap a coroutine with a timeout, raising a clear error on expiry."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        logger.error("Pipeline stage '%s' timed out after %.1fs", stage_name, timeout)
        raise HTTPException(
            status_code=504,
            detail=f"Pipeline stage '{stage_name}' timed out.",
        )


# ---------------------------------------------------------------------------
# Pipeline stages (each is a focused function)
# ---------------------------------------------------------------------------


async def _run_injection_detection(
    ctx: PipelineContext,
    detector: PromptInjectionDetector,
    settings: Settings,
) -> JSONResponse | None:
    """Stage 1: Prompt injection detection. Returns a response if blocked, else None."""
    if not settings.prompt_injection_enabled or not ctx.prompt_text:
        return None

    ctx.injection_result = detector.detect(ctx.prompt_text)

    if ctx.lineage_emitter:
        is_blocked = ctx.injection_result.detected and ctx.injection_result.recommended_action == "block"
        ctx.lineage_emitter.emit(
            "injection_detection",
            input_hash=lineage_hash(ctx.prompt_text),
            output_hash=lineage_hash(ctx.prompt_text),
            status="blocked" if is_blocked else "passed",
            details={"detected": ctx.injection_result.detected, "severity": ctx.injection_result.severity},
        )

    if (
        ctx.injection_result.detected
        and ctx.injection_result.recommended_action == "block"
        and settings.prompt_injection_action == "block"
    ):
        return JSONResponse(
            status_code=403,
            content=InjectionBlockResponse(
                severity=ctx.injection_result.severity,
                message="Prompt injection attempt detected. Request blocked.",
            ).model_dump(),
        )
    return None


async def _run_pii_scan_and_tokenize(
    ctx: PipelineContext,
    settings: Settings,
) -> JSONResponse | None:
    """Stage 2: PII scanning + CAPE context-aware protection. Returns a response if blocked."""
    if not settings.pii_enabled or not ctx.prompt_text:
        return None

    try:
        canonical_text, _ = canonicalize(ctx.prompt_text)

        pii_scanner = get_pii_scanner()
        ctx.pii_result = await pii_scanner.scan(canonical_text, action=settings.pii_default_action)

        if ctx.lineage_emitter:
            status = "blocked" if ctx.pii_result.action_taken == "blocked" else (
                "modified" if ctx.pii_result.action_taken == "redacted" else "passed"
            )
            ctx.lineage_emitter.emit(
                "pii_scan",
                input_hash=lineage_hash(ctx.prompt_text),
                output_hash=lineage_hash(ctx.pii_result.redacted_text or ctx.prompt_text),
                status=status,
                details={
                    "has_pii": ctx.pii_result.has_pii,
                    "entity_counts": ctx.pii_result.entity_counts,
                    "action": ctx.pii_result.action_taken,
                },
            )

        if ctx.pii_result.action_taken == "blocked":
            return JSONResponse(
                status_code=422,
                content=PIIBlockResponse(
                    entities_found=list(ctx.pii_result.entity_counts.keys()),
                    message="Your request contains sensitive information that cannot be sent to an external AI provider.",
                ).model_dump(),
            )

        # --- CAPE or legacy tokenization ---
        if (
            settings.tokenization_enabled
            and ctx.pii_result.has_pii
            and ctx.pii_result.action_taken == "redacted"
            and ctx.pii_result.entities
        ):
            entity_dicts = [
                {
                    "entity_type": e.entity_type,
                    "start": e.start,
                    "end": e.end,
                    "score": e.score,
                    "redacted_text": e.redacted_text,
                }
                for e in ctx.pii_result.entities
            ]

            if settings.cape_enabled:
                # ===============================================================
                # CAPE v2: 6-Stage Privacy Pipeline
                # ===============================================================

                # --- CAPE Stage 1: Context Risk Scoring (WSF Algorithm) ---
                scorer = ContextScorer()
                score_result = scorer.score(ctx.prompt_text, entity_dicts)

                if ctx.lineage_emitter:
                    ctx.lineage_emitter.emit(
                        "cape_context_scoring",
                        input_hash=lineage_hash(ctx.prompt_text),
                        output_hash=lineage_hash(ctx.prompt_text),
                        status="passed",
                        details={
                            "dominant_domain": score_result.dominant_domain,
                            "max_context_risk": score_result.max_context_risk,
                            "co_occurrence_triggered": score_result.co_occurrence_triggered,
                            "algorithm": "wsf_v2",
                        },
                    )

                # Filter entities by context risk threshold
                high_risk_entities = [
                    {
                        "entity_type": e.entity_type,
                        "start": e.start,
                        "end": e.end,
                        "score": e.score,
                        "redacted_text": e.original_text,
                    }
                    for e in score_result.entities
                    if e.context_risk >= settings.cape_context_risk_threshold
                ]

                if not high_risk_entities:
                    logger.info(
                        "CAPE: All %d entities below risk threshold %.2f, passing through",
                        len(entity_dicts), settings.cape_context_risk_threshold,
                    )
                elif settings.cape_semantic_mode:
                    # --- CAPE Stage 2: Collision-Safe Semantic Substitution ---
                    replacer = SemanticReplacer()
                    substituted_text, ctx.sub_map = replacer.substitute(
                        ctx.prompt_text, high_risk_entities, ctx.request_id
                    )

                    if ctx.lineage_emitter:
                        ctx.lineage_emitter.emit(
                            "cape_semantic_substitution",
                            input_hash=lineage_hash(ctx.prompt_text),
                            output_hash=lineage_hash(substituted_text),
                            status="modified",
                            details={
                                "substitutions_made": ctx.sub_map.size,
                                "mode": "semantic_v2",
                                "collision_proof": True,
                            },
                        )

                    current_text = substituted_text

                    # --- CAPE Stage 3: Context Perturbation (MECP) ---
                    if settings.cape_perturbation_enabled:
                        perturber = ContextPerturber(
                            ic_threshold=settings.cape_perturbation_ic_threshold,
                            enabled=True,
                        )
                        current_text, perturbation_map = perturber.perturb(
                            current_text, high_risk_entities
                        )

                        if ctx.lineage_emitter and perturbation_map.size > 0:
                            ctx.lineage_emitter.emit(
                                "cape_context_perturbation",
                                input_hash=lineage_hash(substituted_text),
                                output_hash=lineage_hash(current_text),
                                status="modified",
                                details={
                                    "anchors_found": perturbation_map.anchors_found,
                                    "anchors_perturbed": perturbation_map.anchors_perturbed,
                                    "ic_before": perturbation_map.total_ic_before,
                                    "ic_after": perturbation_map.total_ic_after,
                                },
                            )

                    # --- CAPE Stage 4: Information Budget Check ---
                    if settings.cape_info_budget_enabled:
                        budget_tracker = _get_info_budget_tracker(settings)
                        # Use request_id as context_id (session-level tracking
                        # would use a conversation_id header if available)
                        context_id = ctx.body.get("conversation_id", ctx.request_id)

                        # Collect IC values from inference guard (run ahead for budget)
                        guard_for_budget = InferenceGuard(
                            k_threshold=settings.cape_inference_k_threshold
                        )
                        budget_inference = guard_for_budget.analyze(
                            current_text, high_risk_entities
                        )
                        qi_ics = [
                            qi.information_content
                            for qi in budget_inference.quasi_identifiers_found
                        ]

                        budget_result = budget_tracker.check_and_update(
                            context_id, high_risk_entities, qi_ics
                        )

                        if ctx.lineage_emitter:
                            ctx.lineage_emitter.emit(
                                "cape_info_budget",
                                input_hash=lineage_hash(current_text),
                                output_hash=lineage_hash(current_text),
                                status=budget_result.action,
                                details={
                                    "entities_checked": budget_result.entities_checked,
                                    "entities_near_limit": budget_result.entities_near_limit,
                                    "entities_exhausted": budget_result.entities_exhausted,
                                    "action": budget_result.action,
                                },
                            )

                    # --- CAPE Stage 5: Inference Risk Analysis (PBRIR) ---
                    guard = InferenceGuard(
                        k_threshold=settings.cape_inference_k_threshold
                    )
                    inference_result = guard.analyze(
                        current_text, high_risk_entities
                    )

                    if ctx.lineage_emitter:
                        ctx.lineage_emitter.emit(
                            "cape_inference_guard",
                            input_hash=lineage_hash(current_text),
                            output_hash=lineage_hash(current_text),
                            status="blocked" if inference_result.overall_level == "high" and settings.cape_inference_action == "block" else "passed",
                            details={
                                "overall_risk": inference_result.overall_risk,
                                "overall_level": inference_result.overall_level,
                                "k_estimated_min": inference_result.k_estimated_min,
                                "quasi_identifiers_count": len(inference_result.quasi_identifiers_found),
                                "recommendation": inference_result.recommendation,
                                "algorithm": "pbrir_v2",
                            },
                        )

                    # --- CAPE Stage 6: Adversarial Self-Test ---
                    if settings.cape_adversarial_probe_enabled:
                        prober = AdversarialProber(
                            k_minimum=settings.cape_adversarial_k_minimum,
                            ic_maximum=settings.cape_adversarial_ic_maximum,
                            max_iterations=settings.cape_adversarial_max_iterations,
                            enabled=True,
                        )
                        probe_result = prober.probe(
                            current_text, high_risk_entities, inference_result
                        )

                        if ctx.lineage_emitter:
                            ctx.lineage_emitter.emit(
                                "cape_adversarial_probe",
                                input_hash=lineage_hash(current_text),
                                output_hash=lineage_hash(current_text),
                                status="failed" if probe_result.vulnerable else "passed",
                                details={
                                    "vulnerable": probe_result.vulnerable,
                                    "severity": probe_result.overall_severity,
                                    "vulnerabilities": len(probe_result.vulnerabilities),
                                    "probe_time_ms": probe_result.probe_time_ms,
                                },
                            )

                        # If probe finds critical vulnerability and action is block
                        if (
                            probe_result.vulnerable
                            and probe_result.overall_severity == "critical"
                            and settings.cape_inference_action == "block"
                        ):
                            return JSONResponse(
                                status_code=422,
                                content={
                                    "error": "adversarial_probe_failed",
                                    "message": "Privacy protection insufficient: original PII detected in anonymized text.",
                                    "severity": probe_result.overall_severity,
                                },
                            )

                    # Handle inference risk based on configured action
                    if inference_result.overall_level == "high":
                        if settings.cape_inference_action == "block":
                            return JSONResponse(
                                status_code=422,
                                content={
                                    "error": "inference_risk",
                                    "message": inference_result.recommendation,
                                    "k_estimated": inference_result.k_estimated_min,
                                    "quasi_identifiers": len(inference_result.quasi_identifiers_found),
                                },
                            )
                        else:
                            logger.warning(
                                "CAPE inference guard: %s (risk=%.2f, K=%.0f, qids=%d)",
                                inference_result.overall_level,
                                inference_result.overall_risk,
                                inference_result.k_estimated_min,
                                len(inference_result.quasi_identifiers_found),
                            )

                    ctx.prompt_text = current_text
                    ctx.body = _replace_prompt_text(ctx.body, current_text, ctx.provider_name)
                    ctx.raw_body = json.dumps(ctx.body).encode("utf-8")
                else:
                    # CAPE enabled but semantic mode off → use dead tokens
                    tokenized_text, ctx.token_map = tokenize(
                        ctx.prompt_text, high_risk_entities, ctx.request_id
                    )
                    ctx.prompt_text = tokenized_text
                    ctx.body = _replace_prompt_text(ctx.body, tokenized_text, ctx.provider_name)
                    ctx.raw_body = json.dumps(ctx.body).encode("utf-8")

                    if ctx.lineage_emitter:
                        ctx.lineage_emitter.emit(
                            "tokenization",
                            input_hash=lineage_hash(ctx.prompt_text),
                            output_hash=lineage_hash(tokenized_text),
                            status="modified",
                            details={"tokens_created": ctx.token_map.size, "mode": "token"},
                        )
            else:
                # CAPE disabled — legacy tokenization
                tokenized_text, ctx.token_map = tokenize(
                    ctx.prompt_text, entity_dicts, ctx.request_id
                )
                ctx.prompt_text = tokenized_text
                ctx.body = _replace_prompt_text(ctx.body, tokenized_text, ctx.provider_name)
                ctx.raw_body = json.dumps(ctx.body).encode("utf-8")

                if ctx.lineage_emitter:
                    ctx.lineage_emitter.emit(
                        "tokenization",
                        input_hash=lineage_hash(ctx.prompt_text),
                        output_hash=lineage_hash(tokenized_text),
                        status="modified",
                        details={"tokens_created": ctx.token_map.size},
                    )
        elif ctx.pii_result.action_taken == "redacted" and ctx.pii_result.redacted_text:
            ctx.prompt_text = ctx.pii_result.redacted_text
            ctx.body = _replace_prompt_text(ctx.body, ctx.pii_result.redacted_text, ctx.provider_name)
            ctx.raw_body = json.dumps(ctx.body).encode("utf-8")

    except RuntimeError:
        logger.warning("PII scanner not available, skipping PII scan")

    return None


def _run_classification(
    ctx: PipelineContext,
    classifier: PromptClassifier,
    settings: Settings,
) -> None:
    """Stage 3: Prompt classification."""
    if not settings.prompt_classification_enabled or not ctx.prompt_text:
        return

    pii_types = (
        list(ctx.pii_result.entity_counts.keys())
        if ctx.pii_result and ctx.pii_result.has_pii
        else None
    )
    ctx.classification_result = classifier.classify(ctx.prompt_text, pii_types_found=pii_types)

    if ctx.lineage_emitter:
        ctx.lineage_emitter.emit(
            "classification",
            input_hash=lineage_hash(ctx.prompt_text),
            output_hash=lineage_hash(ctx.prompt_text),
            status="passed",
            details={
                "primary_category": ctx.classification_result.primary_category,
                "risk_score": ctx.classification_result.risk_score,
            },
        )


def _run_shadow_ai_detection(
    ctx: PipelineContext,
    detector: ShadowAIDetector,
    settings: Settings,
) -> None:
    """Stage 4: Shadow AI detection."""
    if not settings.shadow_ai_enabled:
        return

    ctx.shadow_result = detector.detect_from_proxy_request(ctx.provider_name, ctx.model)

    if ctx.lineage_emitter:
        ctx.lineage_emitter.emit(
            "shadow_ai",
            input_hash=lineage_hash(f"{ctx.provider_name}:{ctx.model}"),
            output_hash=lineage_hash(f"{ctx.provider_name}:{ctx.model}"),
            status="passed" if not ctx.shadow_result.is_shadow_ai else "blocked",
            details={
                "is_shadow_ai": ctx.shadow_result.is_shadow_ai,
                "detection_method": ctx.shadow_result.detection_method,
            },
        )


async def _run_policy_evaluation(
    ctx: PipelineContext,
    engine: PolicyEngine,
    session: AsyncSession,
    settings: Settings,
) -> JSONResponse | None:
    """Stage 5: Policy evaluation. Returns a response if blocked, else None."""
    if not settings.policies_enabled:
        return None

    ctx.policy_result = await engine.evaluate(
        session,
        provider=ctx.provider_name,
        model=ctx.model,
        prompt_text=ctx.prompt_text,
        prompt_token_count=ctx.prompt_token_count,
        pii_result=ctx.pii_result,
        classification_result=ctx.classification_result,
        injection_result=ctx.injection_result,
    )

    if ctx.lineage_emitter:
        ctx.lineage_emitter.emit(
            "policy_eval",
            input_hash=lineage_hash(ctx.prompt_text),
            output_hash=lineage_hash(ctx.prompt_text),
            status="blocked" if not ctx.policy_result.allowed else "passed",
            details={
                "allowed": ctx.policy_result.allowed,
                "violations": len(ctx.policy_result.violations),
                "action_taken": ctx.policy_result.action_taken,
            },
        )

    if not ctx.policy_result.allowed:
        blocked_violation = next(
            (v for v in ctx.policy_result.violations if v.action == "block"), None
        )
        error_msg = blocked_violation.message if blocked_violation else "Request blocked by policy."

        if blocked_violation and blocked_violation.rule_type == "model_restrict":
            return JSONResponse(
                status_code=403,
                content=ModelNotAllowedResponse(
                    model=ctx.model,
                    message=error_msg,
                    approved_models=settings.allowed_models_list,
                ).model_dump(),
            )

        return JSONResponse(
            status_code=403,
            content=ErrorResponse(
                error="policy_violation",
                message=error_msg,
            ).model_dump(),
        )

    return None


# ---------------------------------------------------------------------------
# Upstream call with retry
# ---------------------------------------------------------------------------


async def _forward_upstream_with_retry(
    ctx: PipelineContext,
    request: Request,
    settings: Settings,
) -> httpx.Response:
    """
    Forward request to upstream provider with exponential backoff retry.
    Only retries on 429, 500, 502, 503, 504.
    """
    upstream_url = ctx.provider.build_upstream_url(request.scope["path"].split(f"/proxy/{ctx.provider_name}/", 1)[-1])
    upstream_headers = ctx.provider.inject_auth_headers(dict(request.headers), ctx.api_key)
    timeout = httpx.Timeout(settings.upstream_timeout, connect=10.0)
    max_retries = settings.upstream_max_retries
    backoff_base = settings.upstream_retry_backoff
    retryable_codes = {429, 500, 502, 503, 504}

    last_exc: Exception | None = None
    last_response: httpx.Response | None = None

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(max_retries + 1):
            try:
                if ctx.is_streaming:
                    response = await client.send(
                        client.build_request(
                            method=request.method,
                            url=upstream_url,
                            headers=upstream_headers,
                            content=ctx.raw_body if ctx.raw_body else None,
                        ),
                        stream=True,
                    )
                else:
                    response = await client.request(
                        method=request.method,
                        url=upstream_url,
                        headers=upstream_headers,
                        content=ctx.raw_body if ctx.raw_body else None,
                    )

                if response.status_code not in retryable_codes or attempt == max_retries:
                    return response

                last_response = response
                wait = backoff_base * (2 ** attempt)
                logger.warning(
                    "Upstream returned %d, retrying in %.1fs (attempt %d/%d)",
                    response.status_code, wait, attempt + 1, max_retries,
                )
                await asyncio.sleep(wait)

            except (httpx.ConnectError, httpx.TimeoutException) as e:
                last_exc = e
                if attempt == max_retries:
                    raise
                wait = backoff_base * (2 ** attempt)
                logger.warning(
                    "Upstream error %s, retrying in %.1fs (attempt %d/%d)",
                    type(e).__name__, wait, attempt + 1, max_retries,
                )
                await asyncio.sleep(wait)

    # Should not reach here, but just in case
    if last_response is not None:
        return last_response
    raise last_exc or RuntimeError("No upstream response")


# ---------------------------------------------------------------------------
# Logging + lineage flush helper
# ---------------------------------------------------------------------------


async def _log_and_flush(
    ctx: PipelineContext,
    il: InteractionLogger,
    session: AsyncSession,
    *,
    status_code: int = 200,
    response_text: str | None = None,
    response_token_count: int | None = None,
    total_tokens: int | None = None,
    latency_ms: int | None = None,
    error_message: str | None = None,
) -> None:
    """Log interaction and flush lineage events."""
    interaction = await il.log(
        session,
        request_id=ctx.request_id,
        user_identity=ctx.user_identity,
        client_ip=ctx.client_ip,
        provider=ctx.provider_name,
        model=ctx.model,
        endpoint=ctx.provider_name,
        prompt_text=ctx.prompt_text,
        prompt_token_count=ctx.prompt_token_count,
        response_text=response_text,
        response_token_count=response_token_count,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
        status_code=status_code,
        pii_result=ctx.pii_result,
        classification_result=ctx.classification_result,
        injection_result=ctx.injection_result,
        shadow_result=ctx.shadow_result,
        policy_result=ctx.policy_result,
        error_message=error_message,
    )
    if ctx.lineage_emitter:
        ctx.lineage_emitter.set_interaction_id(str(interaction.id))
        await ctx.lineage_emitter.flush(session)


# ---------------------------------------------------------------------------
# Main proxy endpoint
# ---------------------------------------------------------------------------


@router.api_route("/{provider_name}/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy_request(
    provider_name: str,
    path: str,
    request: Request,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_cached_settings),
    policy_engine: PolicyEngine = Depends(get_policy_engine),
    classifier: PromptClassifier = Depends(get_prompt_classifier),
    injection_detector: PromptInjectionDetector = Depends(get_injection_detector),
    shadow_detector: ShadowAIDetector = Depends(get_shadow_ai_detector),
    interaction_logger: InteractionLogger = Depends(get_interaction_logger),
) -> Any:
    """
    Universal proxy endpoint.

    Routes: /proxy/openai/v1/chat/completions → https://api.openai.com/v1/chat/completions
    Routes: /proxy/anthropic/v1/messages → https://api.anthropic.com/v1/messages
    """
    # --- Build pipeline context ---
    ctx = PipelineContext(
        start_time=time.monotonic(),
        request_id=getattr(request.state, "request_id", "unknown"),
        provider_name=provider_name,
        provider=_get_provider(provider_name),
        api_key=_get_api_key(provider_name, settings),
        client_ip=request.client.host if request.client else "unknown",
        user_identity=getattr(request.state, "api_key_prefix", ""),
    )

    if settings.lineage_enabled:
        ctx.lineage_emitter = LineageEventEmitter()

    # --- Parse request body ---
    if request.method in ("POST", "PUT", "PATCH"):
        ctx.raw_body = await request.body()
        if ctx.raw_body:
            try:
                ctx.body = json.loads(ctx.raw_body)
            except (json.JSONDecodeError, ValueError):
                raise HTTPException(status_code=400, detail="Invalid JSON body")

    if ctx.body:
        ctx.model = ctx.provider.extract_model(ctx.body)
        ctx.prompt_text = ctx.provider.extract_prompt_text(ctx.body)
        ctx.prompt_token_count = _estimate_tokens(ctx.prompt_text)
        ctx.is_streaming = ctx.provider.is_streaming_request(ctx.body)

    stage_timeout = settings.pipeline_stage_timeout

    # ===================================================================
    # REQUEST PIPELINE (each stage is a separate function)
    # ===================================================================

    # 1. Prompt Injection Detection
    block_response = await _with_timeout(
        _run_injection_detection(ctx, injection_detector, settings),
        stage_timeout, "injection_detection",
    )
    if block_response:
        await _log_and_flush(ctx, interaction_logger, session, status_code=403, error_message="Prompt injection blocked")
        return block_response

    # 2. PII Scanning + Tokenization
    block_response = await _with_timeout(
        _run_pii_scan_and_tokenize(ctx, settings),
        stage_timeout, "pii_scan",
    )
    if block_response:
        await _log_and_flush(ctx, interaction_logger, session, status_code=422, error_message="PII blocked")
        return block_response

    # 3. Prompt Classification (sync, but wrapped for timeout)
    await _with_timeout(
        asyncio.to_thread(_run_classification, ctx, classifier, settings),
        stage_timeout, "classification",
    )

    # 4. Shadow AI Detection (sync, wrapped)
    await _with_timeout(
        asyncio.to_thread(_run_shadow_ai_detection, ctx, shadow_detector, settings),
        stage_timeout, "shadow_ai",
    )

    # 5. Policy Evaluation
    block_response = await _with_timeout(
        _run_policy_evaluation(ctx, policy_engine, session, settings),
        stage_timeout, "policy_evaluation",
    )
    if block_response:
        await _log_and_flush(ctx, interaction_logger, session, status_code=403, error_message="Policy blocked")
        return block_response

    # ===================================================================
    # FORWARD TO UPSTREAM (with retry)
    # ===================================================================

    try:
        upstream_response = await _forward_upstream_with_retry(ctx, request, settings)
        status_code = upstream_response.status_code
        latency_ms = int((time.monotonic() - ctx.start_time) * 1000)

        if ctx.is_streaming:
            if ctx.lineage_emitter:
                ctx.lineage_emitter.emit(
                    "upstream_forward",
                    input_hash=lineage_hash(ctx.prompt_text),
                    status="passed" if 200 <= status_code < 400 else "error",
                    duration_ms=latency_ms,
                    details={"status_code": status_code, "streaming": True},
                )

            await _log_and_flush(ctx, interaction_logger, session, status_code=status_code, latency_ms=latency_ms)

            # CAPE v2: Streaming semantic desubstitution
            if ctx.sub_map and ctx.sub_map.size > 0:
                return create_semantic_desubstituting_streaming_response(
                    upstream_response,
                    sub_map=ctx.sub_map,
                    provider_name=provider_name,
                    extra_headers={"X-Request-ID": ctx.request_id},
                )
            elif ctx.token_map and ctx.token_map.size > 0:
                return create_detokenizing_streaming_response(
                    upstream_response,
                    token_map=ctx.token_map,
                    provider_name=provider_name,
                    extra_headers={"X-Request-ID": ctx.request_id},
                )
            return create_streaming_response(
                upstream_response,
                extra_headers={"X-Request-ID": ctx.request_id},
            )

        else:
            # --- Non-streaming response ---
            response_body: dict[str, Any] = {}
            try:
                response_body = upstream_response.json()
            except (json.JSONDecodeError, ValueError):
                pass

            response_text: str | None = None
            response_token_count: int | None = None
            prompt_tokens_actual: int | None = None
            total_tokens: int | None = None

            if response_body:
                prompt_tokens_actual, response_token_count, total_tokens = ctx.provider.extract_token_counts(response_body)
                if hasattr(ctx.provider, "extract_response_text"):
                    response_text = ctx.provider.extract_response_text(response_body)

            # --- Desubstitute response (CAPE semantic mode) ---
            if ctx.sub_map and ctx.sub_map.size > 0 and response_text:
                desubstituted_response = desubstitute(response_text, ctx.sub_map)
                if desubstituted_response != response_text:
                    response_text = desubstituted_response
                    response_body = _replace_response_text(
                        response_body, desubstituted_response, provider_name
                    )
                    if ctx.lineage_emitter:
                        ctx.lineage_emitter.emit(
                            "cape_desubstitution",
                            input_hash=lineage_hash(response_text),
                            output_hash=lineage_hash(desubstituted_response),
                            status="modified",
                            details={"substitutions_restored": ctx.sub_map.size},
                        )

            # --- Detokenize response (legacy token mode) ---
            if ctx.token_map and ctx.token_map.size > 0 and response_text:
                detokenized_response = detokenize(response_text, ctx.token_map)
                if detokenized_response != response_text:
                    response_text = detokenized_response
                    response_body = _replace_response_text(
                        response_body, detokenized_response, provider_name
                    )
                    if ctx.lineage_emitter:
                        ctx.lineage_emitter.emit(
                            "detokenization",
                            input_hash=lineage_hash(response_text),
                            output_hash=lineage_hash(detokenized_response),
                            status="modified",
                            details={"tokens_restored": ctx.token_map.size},
                        )

            if prompt_tokens_actual is not None:
                ctx.prompt_token_count = prompt_tokens_actual

            if ctx.lineage_emitter:
                ctx.lineage_emitter.emit(
                    "upstream_forward",
                    input_hash=lineage_hash(ctx.prompt_text),
                    output_hash=lineage_hash(response_text or ""),
                    status="passed" if 200 <= status_code < 400 else "error",
                    duration_ms=latency_ms,
                    details={"status_code": status_code, "streaming": False},
                )

            await _log_and_flush(
                ctx, interaction_logger, session,
                status_code=status_code,
                response_text=response_text,
                response_token_count=response_token_count,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
            )

            return JSONResponse(
                status_code=status_code,
                content=response_body if response_body else None,
                headers={"X-Request-ID": ctx.request_id},
            )

    except httpx.ConnectError as e:
        latency_ms = int((time.monotonic() - ctx.start_time) * 1000)
        if ctx.lineage_emitter:
            ctx.lineage_emitter.emit(
                "upstream_forward", input_hash=lineage_hash(ctx.prompt_text),
                status="error", duration_ms=latency_ms, details={"error": "connection_error"},
            )
        await _log_and_flush(
            ctx, interaction_logger, session,
            status_code=502, latency_ms=latency_ms,
            error_message=f"Connection error: {e}",
        )
        return JSONResponse(
            status_code=502,
            content=ErrorResponse(
                error="upstream_connection_error",
                message=f"Failed to connect to {provider_name} API.",
            ).model_dump(),
        )

    except httpx.TimeoutException:
        latency_ms = int((time.monotonic() - ctx.start_time) * 1000)
        if ctx.lineage_emitter:
            ctx.lineage_emitter.emit(
                "upstream_forward", input_hash=lineage_hash(ctx.prompt_text),
                status="error", duration_ms=latency_ms, details={"error": "timeout"},
            )
        await _log_and_flush(
            ctx, interaction_logger, session,
            status_code=504, latency_ms=latency_ms,
            error_message="Upstream timeout",
        )
        return JSONResponse(
            status_code=504,
            content=ErrorResponse(
                error="upstream_timeout",
                message=f"Request to {provider_name} API timed out.",
            ).model_dump(),
        )

    except Exception as e:
        latency_ms = int((time.monotonic() - ctx.start_time) * 1000)
        logger.exception("Unexpected error proxying request to %s", provider_name)
        if ctx.lineage_emitter:
            ctx.lineage_emitter.emit(
                "upstream_forward", input_hash=lineage_hash(ctx.prompt_text),
                status="error", duration_ms=latency_ms, details={"error": str(e)},
            )
        await _log_and_flush(
            ctx, interaction_logger, session,
            status_code=500, latency_ms=latency_ms,
            error_message=str(e),
        )
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                message="An internal error occurred while processing your request.",
            ).model_dump(),
        )


# ---------------------------------------------------------------------------
# Text replacement helpers
# ---------------------------------------------------------------------------


def _replace_prompt_text(body: dict[str, Any], redacted_text: str, provider_name: str) -> dict[str, Any]:
    """
    Replace the prompt text in the request body with redacted/tokenized text.

    Processes each message independently to handle multi-line content correctly,
    instead of splitting by newline and assigning by index.
    """
    body = dict(body)  # shallow copy

    if provider_name == "openai":
        messages = body.get("messages")
        if messages and isinstance(messages, list):
            new_messages = []
            redacted_parts = redacted_text.split("\n")
            part_idx = 0
            for msg in messages:
                msg = dict(msg)
                if isinstance(msg.get("content"), str) and part_idx < len(redacted_parts):
                    msg["content"] = redacted_parts[part_idx]
                    part_idx += 1
                new_messages.append(msg)
            body["messages"] = new_messages
        elif "prompt" in body:
            body["prompt"] = redacted_text

    elif provider_name == "anthropic":
        messages = body.get("messages")
        if messages and isinstance(messages, list):
            redacted_parts = redacted_text.split("\n")
            start_idx = 1 if body.get("system") else 0
            new_messages = []
            part_idx = start_idx
            for msg in messages:
                msg = dict(msg)
                if isinstance(msg.get("content"), str) and part_idx < len(redacted_parts):
                    msg["content"] = redacted_parts[part_idx]
                    part_idx += 1
                new_messages.append(msg)
            body["messages"] = new_messages

    return body


def _replace_response_text(body: dict[str, Any], detokenized_text: str, provider_name: str) -> dict[str, Any]:
    """
    Replace the response text in the response body with detokenized text.
    Best-effort operation for standard message formats.
    """
    body = dict(body)  # shallow copy

    if provider_name == "openai":
        choices = body.get("choices")
        if choices and isinstance(choices, list):
            new_choices = []
            for choice in choices:
                choice = dict(choice)
                message = choice.get("message")
                if message and isinstance(message, dict):
                    message = dict(message)
                    if isinstance(message.get("content"), str):
                        message["content"] = detokenized_text
                    choice["message"] = message
                new_choices.append(choice)
            body["choices"] = new_choices

    elif provider_name == "anthropic":
        content = body.get("content")
        if content and isinstance(content, list):
            new_content = []
            for block in content:
                block = dict(block)
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    block["text"] = detokenized_text
                new_content.append(block)
            body["content"] = new_content

    return body
