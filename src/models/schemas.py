"""Pydantic v2 request/response schemas for AegisGate.

Every API-facing data structure lives here so that routers, services,
and tests can import from a single canonical location.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# PII Scanner Results
# ---------------------------------------------------------------------------

class PIIEntity(BaseModel):
    """A single PII entity detected in text."""

    entity_type: str
    start: int
    end: int
    score: float
    redacted_text: str | None = None


class PIIScanResult(BaseModel):
    """Aggregated result from the PII scanning pipeline."""

    has_pii: bool
    entities: list[PIIEntity]
    action_taken: str | None = None  # "redacted", "blocked", "logged"
    redacted_text: str | None = None
    entity_counts: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Classification Results
# ---------------------------------------------------------------------------

class CategoryMatch(BaseModel):
    """A single content-category match with confidence score."""

    category: str
    confidence: float
    matched_indicators: list[str]
    indicator_count: int


class ClassificationResult(BaseModel):
    """Full classification output for a prompt or response."""

    categories: list[CategoryMatch]
    primary_category: str
    risk_score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Injection Detection Results
# ---------------------------------------------------------------------------

class PatternMatch(BaseModel):
    """A single pattern that matched during injection detection."""

    category: str
    pattern: str
    matched_text: str
    position: int
    confidence: float


class InjectionDetectionResult(BaseModel):
    """Aggregate result from the prompt-injection detector."""

    detected: bool
    severity: str  # "none", "low", "medium", "high"
    patterns_matched: list[PatternMatch]
    recommended_action: str  # "allow", "warn", "block"


# ---------------------------------------------------------------------------
# Shadow AI Results
# ---------------------------------------------------------------------------

class ShadowAIDetectionResult(BaseModel):
    """Result of shadow-AI traffic detection."""

    is_shadow_ai: bool
    detection_method: str | None = None
    target_domain: str | None = None
    target_provider: str | None = None
    action_taken: str = "logged"


# ---------------------------------------------------------------------------
# Policy Results
# ---------------------------------------------------------------------------

class PolicyViolation(BaseModel):
    """A single policy violation triggered during evaluation."""

    policy_id: str
    policy_name: str
    rule_type: str
    action: str
    message: str


class PolicyEvaluationResult(BaseModel):
    """Aggregate result of the policy engine evaluation."""

    allowed: bool
    violations: list[PolicyViolation]
    action_taken: str | None = None


# ---------------------------------------------------------------------------
# Proxy Schemas
# ---------------------------------------------------------------------------

class ProxyRequest(BaseModel):
    """Inbound request to be forwarded to a downstream AI provider."""

    provider: str
    endpoint: str
    method: str = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    model: str | None = None


class ProxyResponse(BaseModel):
    """Structured response returned from the proxy layer."""

    status_code: int
    headers: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    latency_ms: int = 0


# ---------------------------------------------------------------------------
# Inventory Schemas
# ---------------------------------------------------------------------------

class AISystemOut(BaseModel):
    """Read representation of a tracked AI system."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    provider: str
    model: str
    model_family: str | None
    first_seen: datetime
    last_seen: datetime
    total_requests: int
    total_tokens: int
    unique_users: int
    risk_tier: str
    data_categories_seen: list[str] | None
    deployment_status: str
    owner: str | None
    purpose: str | None
    review_date: datetime | None
    regulatory_flags: list[str] | None


class AISystemUpdate(BaseModel):
    """Fields that may be patched on an existing AI system record."""

    owner: str | None = None
    purpose: str | None = None
    review_date: datetime | None = None
    deployment_status: str | None = None
    regulatory_flags: list[str] | None = None


class InventoryListResponse(BaseModel):
    """Paginated inventory listing with summary counts."""

    systems: list[AISystemOut]
    total_systems: int
    unreviewed_count: int
    high_risk_count: int


class DataFlowEntry(BaseModel):
    """Token/request volume for a single provider+model pair."""

    provider: str
    model: str
    request_count: int
    percentage: float


class DataFlowCategory(BaseModel):
    """Data-flow breakdown for one content category."""

    category: str
    providers: list[DataFlowEntry]


class DataFlowResponse(BaseModel):
    """Complete data-flow map returned by the inventory API."""

    data_flows: list[DataFlowCategory]


# ---------------------------------------------------------------------------
# Audit Schemas
# ---------------------------------------------------------------------------

class AuditEventOut(BaseModel):
    """Read representation of an audit-log event."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    timestamp: datetime
    event_type: str
    actor: str
    details: dict[str, Any]


class InteractionOut(BaseModel):
    """Read representation of a single proxied interaction."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    request_id: str
    timestamp: datetime
    provider: str
    model: str
    endpoint: str
    prompt_token_count: int
    response_token_count: int | None
    total_tokens: int | None
    latency_ms: int | None
    status_code: int
    pii_detected: bool
    pii_types_found: list[str] | None
    pii_action_taken: str | None
    prompt_categories: list[str] | None
    prompt_risk_score: float | None
    injection_detected: bool
    injection_action_taken: str | None
    is_shadow_ai: bool
    policy_violations: list[dict] | None
    policy_action_taken: str | None
    risk_classification: str


class InteractionListResponse(BaseModel):
    """Paginated list of interactions with metadata."""

    interactions: list[InteractionOut]
    total: int
    page: int
    page_size: int


class ComplianceEvidenceExport(BaseModel):
    """Compliance evidence bundle for regulatory export."""

    export_format: str
    generated_at: datetime
    period_start: datetime
    period_end: datetime
    total_interactions: int
    summary: dict[str, Any]
    data: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Dashboard Schemas
# ---------------------------------------------------------------------------

class DashboardStats(BaseModel):
    """Aggregate statistics shown on the main dashboard."""

    total_interactions: int
    interactions_today: int
    total_tokens: int
    unique_users: int
    pii_detections: int
    injection_attempts: int
    shadow_ai_events: int
    policy_violations_count: int
    active_models: int
    risk_breakdown: dict[str, int]
    top_models: list[dict[str, Any]]
    top_categories: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Lightweight health-check response."""

    status: str = "healthy"
    version: str = "0.1.0"
    database: str = "connected"
    pii_scanner: str = "ready"
    uptime_seconds: float = 0.0


# ---------------------------------------------------------------------------
# API Key Schemas
# ---------------------------------------------------------------------------

class APIKeyCreate(BaseModel):
    """Payload for creating a new API key."""

    name: str
    scopes: list[str] = Field(default_factory=lambda: ["proxy"])
    rate_limit_override: int | None = None
    expires_in_days: int | None = None


class APIKeyOut(BaseModel):
    """Read representation of an API key (secret never exposed)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    key_prefix: str
    name: str
    scopes: list[str]
    is_active: bool
    created_at: datetime
    expires_at: datetime | None


class APIKeyCreateResponse(BaseModel):
    """Returned exactly once when a new API key is created."""

    key: str  # Only returned once at creation
    details: APIKeyOut


# ---------------------------------------------------------------------------
# Policy CRUD Schemas
# ---------------------------------------------------------------------------

class PolicyCreate(BaseModel):
    """Payload for creating a new policy rule."""

    name: str
    description: str = ""
    rule_type: str
    rule_config: dict[str, Any]
    action: str = "block"
    enabled: bool = True
    priority: int = 100


class PolicyOut(BaseModel):
    """Read representation of a policy rule."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str
    rule_type: str
    rule_config: dict[str, Any]
    action: str
    enabled: bool
    priority: int
    created_at: datetime
    updated_at: datetime


class PolicyUpdate(BaseModel):
    """Partial-update payload for an existing policy rule."""

    name: str | None = None
    description: str | None = None
    rule_config: dict[str, Any] | None = None
    action: str | None = None
    enabled: bool | None = None
    priority: int | None = None


# ---------------------------------------------------------------------------
# Error Schemas
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    """Generic error envelope."""

    error: str
    message: str
    details: dict[str, Any] | None = None


class PIIBlockResponse(BaseModel):
    """Returned when a request is blocked due to PII detection."""

    error: str = "request_blocked"
    reason: str = "sensitive_data_detected"
    entities_found: list[str]
    message: str


class ModelNotAllowedResponse(BaseModel):
    """Returned when the requested model is not on the allow-list."""

    error: str = "model_not_allowed"
    model: str
    message: str
    approved_models: list[str]


class InjectionBlockResponse(BaseModel):
    """Returned when a prompt-injection attempt is blocked."""

    error: str = "prompt_injection_detected"
    severity: str
    message: str


# ---------------------------------------------------------------------------
# Lineage Schemas
# ---------------------------------------------------------------------------

class LineageEventOut(BaseModel):
    """Read representation of a single lineage event."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    interaction_id: str
    stage: str
    sequence_number: int
    timestamp: datetime
    duration_ms: int | None
    input_hash: str
    output_hash: str | None
    status: str
    details: dict[str, Any] | None
    event_hash: str


class LineageNodeOut(BaseModel):
    """A node in the lineage graph."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    node_type: str
    stage: str
    label: str
    status: str
    metadata: dict[str, Any] | None = None


class LineageEdgeOut(BaseModel):
    """A directed edge in the lineage graph."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    source_node_id: str
    target_node_id: str
    edge_type: str
    metadata: dict[str, Any] | None = None


class LineageGraphResponse(BaseModel):
    """Full lineage graph for a single interaction."""

    interaction_id: str
    nodes: list[LineageNodeOut]
    edges: list[LineageEdgeOut]
    events: list[LineageEventOut]
    chain_valid: bool


class DataFlowAggregation(BaseModel):
    """Aggregated data flow statistics for a single pipeline stage."""

    stage: str
    total_events: int
    passed: int
    blocked: int
    modified: int
    avg_duration_ms: float | None


class DataFlowAggregateResponse(BaseModel):
    """Response for the aggregated data-flow endpoint."""

    period_start: datetime | None
    period_end: datetime | None
    total_interactions: int
    stages: list[DataFlowAggregation]


# ---------------------------------------------------------------------------
# Policy Simulation Schemas
# ---------------------------------------------------------------------------

class SimulationRequest(BaseModel):
    """Request to run a policy simulation."""

    name: str
    description: str = ""
    proposed_policy: PolicyCreate
    filter_criteria: dict[str, Any] | None = None


class SimulationResultOut(BaseModel):
    """One interaction's outcome in a simulation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    interaction_id: str
    would_violate: bool
    action: str
    violation_message: str | None
    interaction_summary: dict[str, Any] | None


class SimulationOut(BaseModel):
    """Read representation of a policy simulation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str | None
    status: str
    proposed_policy: dict[str, Any]
    filter_criteria: dict[str, Any] | None
    total_interactions: int
    would_block: int
    would_warn: int
    would_allow: int
    impact_percentage: float | None
    error_message: str | None
    created_at: datetime
    completed_at: datetime | None


class SimulationDetailResponse(BaseModel):
    """Simulation with paginated per-interaction results."""

    simulation: SimulationOut
    results: list[SimulationResultOut]
    total_results: int
    page: int
    page_size: int


class SimulationListResponse(BaseModel):
    """Paginated list of simulations."""

    simulations: list[SimulationOut]
    total: int
    page: int
    page_size: int
