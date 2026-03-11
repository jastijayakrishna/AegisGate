"""
SQLAlchemy 2.0 async ORM models for AegisGate.

Defines all persistent tables: interactions, policies, api_keys,
audit_events, ai_inventory, shadow_ai_events, lineage_events,
lineage_nodes, lineage_edges, policy_simulations, and simulation_results.
"""

from __future__ import annotations

import datetime
import uuid
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base


# ---------------------------------------------------------------------------
# interactions -- every proxied LLM request / response pair
# ---------------------------------------------------------------------------

class Interaction(Base):
    __tablename__ = "interactions"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    request_id: Mapped[str] = mapped_column(String(64))
    timestamp: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
        index=True,
    )
    user_identity_hash: Mapped[str] = mapped_column(String(64))
    client_ip_hash: Mapped[str] = mapped_column(String(64))
    provider: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(128))
    endpoint: Mapped[str] = mapped_column(String(256))
    prompt_hash: Mapped[str] = mapped_column(String(64))
    prompt_token_count: Mapped[int] = mapped_column(Integer)
    response_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True,
    )
    response_token_count: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True,
    )
    total_tokens: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True,
    )
    latency_ms: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True,
    )
    status_code: Mapped[int] = mapped_column(Integer)

    # PII detection
    pii_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    pii_types_found: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )
    pii_action_taken: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True,
    )

    # Prompt classification
    prompt_categories: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )
    prompt_risk_score: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True,
    )

    # Injection detection
    injection_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    injection_patterns: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )
    injection_action_taken: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True,
    )

    # Shadow AI
    is_shadow_ai: Mapped[bool] = mapped_column(Boolean, default=False)

    # Policy enforcement
    policy_violations: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )
    policy_action_taken: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True,
    )

    # Risk
    risk_classification: Mapped[str] = mapped_column(
        String(32), default="low",
    )

    # Flexible metadata (trailing underscore avoids SA reserved name)
    metadata_: Mapped[Optional[Any]] = mapped_column(
        "metadata_", JSON, nullable=True,
    )

    error_message: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
    )

    __table_args__ = (
        Index("ix_interactions_provider", "provider"),
        Index("ix_interactions_model", "model"),
        Index("ix_interactions_risk_classification", "risk_classification"),
        Index("ix_interactions_pii_detected", "pii_detected"),
        Index("ix_interactions_user_identity_hash", "user_identity_hash"),
        Index("ix_interactions_injection_detected", "injection_detected"),
        Index("ix_interactions_is_shadow_ai", "is_shadow_ai"),
    )

    def __repr__(self) -> str:
        return (
            f"<Interaction id={self.id!s} provider={self.provider!r} "
            f"model={self.model!r} status={self.status_code}>"
        )


# ---------------------------------------------------------------------------
# policies -- governance rules evaluated by the pipeline
# ---------------------------------------------------------------------------

class Policy(Base):
    __tablename__ = "policies"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(String(256), unique=True)
    description: Mapped[str] = mapped_column(Text)
    rule_type: Mapped[str] = mapped_column(String(64))
    rule_config: Mapped[Any] = mapped_column(JSON)
    action: Mapped[str] = mapped_column(String(32))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    priority: Mapped[int] = mapped_column(Integer, default=100)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
        onupdate=lambda: datetime.datetime.now(datetime.UTC),
    )

    def __repr__(self) -> str:
        return (
            f"<Policy id={self.id!s} name={self.name!r} "
            f"enabled={self.enabled}>"
        )


# ---------------------------------------------------------------------------
# api_keys -- authentication tokens for AegisGate callers
# ---------------------------------------------------------------------------

class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    key_prefix: Mapped[str] = mapped_column(String(8))
    name: Mapped[str] = mapped_column(String(256))
    scopes: Mapped[Any] = mapped_column(JSON)
    rate_limit_override: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True,
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_used_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
    )
    expires_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )

    def __repr__(self) -> str:
        return (
            f"<ApiKey id={self.id!s} prefix={self.key_prefix!r} "
            f"active={self.is_active}>"
        )


# ---------------------------------------------------------------------------
# audit_events -- immutable log of administrative / security actions
# ---------------------------------------------------------------------------

class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    timestamp: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(64))
    actor: Mapped[str] = mapped_column(String(256))
    details: Mapped[Any] = mapped_column(JSON)
    ip_address_hash: Mapped[str] = mapped_column(String(64))

    def __repr__(self) -> str:
        return (
            f"<AuditEvent id={self.id!s} type={self.event_type!r} "
            f"actor={self.actor!r}>"
        )


# ---------------------------------------------------------------------------
# ai_inventory -- discovered AI models and their usage metadata
# ---------------------------------------------------------------------------

class AiInventory(Base):
    __tablename__ = "ai_inventory"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    provider: Mapped[str] = mapped_column(String(64), index=True)
    model: Mapped[str] = mapped_column(String(128))
    model_family: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True,
    )
    first_seen: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
    )
    last_seen: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
    )
    total_requests: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    unique_users: Mapped[int] = mapped_column(Integer, default=0)
    risk_tier: Mapped[str] = mapped_column(
        String(32), default="unassessed",
    )
    data_categories_seen: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )
    deployment_status: Mapped[str] = mapped_column(
        String(32), default="active",
    )
    owner: Mapped[Optional[str]] = mapped_column(
        String(256), nullable=True,
    )
    purpose: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
    )
    review_date: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    regulatory_flags: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
        onupdate=lambda: datetime.datetime.now(datetime.UTC),
    )
    metadata_: Mapped[Optional[Any]] = mapped_column(
        "metadata_", JSON, nullable=True,
    )

    def __repr__(self) -> str:
        return (
            f"<AiInventory id={self.id!s} provider={self.provider!r} "
            f"model={self.model!r} status={self.deployment_status!r}>"
        )


# ---------------------------------------------------------------------------
# shadow_ai_events -- unapproved AI service usage detections
# ---------------------------------------------------------------------------

class ShadowAiEvent(Base):
    __tablename__ = "shadow_ai_events"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    timestamp: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
        index=True,
    )
    detection_method: Mapped[str] = mapped_column(String(64))
    target_domain: Mapped[str] = mapped_column(String(256))
    target_provider: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True,
    )
    user_identity_hash: Mapped[str] = mapped_column(String(64))
    client_ip_hash: Mapped[str] = mapped_column(String(64))
    request_path: Mapped[Optional[str]] = mapped_column(
        String(512), nullable=True,
    )
    action_taken: Mapped[str] = mapped_column(String(32))
    is_resolved: Mapped[bool] = mapped_column(Boolean, default=False)
    resolved_by: Mapped[Optional[str]] = mapped_column(
        String(256), nullable=True,
    )
    resolved_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    notes: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
    )

    def __repr__(self) -> str:
        return (
            f"<ShadowAiEvent id={self.id!s} domain={self.target_domain!r} "
            f"method={self.detection_method!r} resolved={self.is_resolved}>"
        )


# ---------------------------------------------------------------------------
# lineage_events -- structured events emitted at each pipeline stage
# ---------------------------------------------------------------------------

class LineageEvent(Base):
    __tablename__ = "lineage_events"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    interaction_id: Mapped[str] = mapped_column(String(36))
    stage: Mapped[str] = mapped_column(String(64))
    sequence_number: Mapped[int] = mapped_column(Integer)
    timestamp: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
    )
    duration_ms: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True,
    )
    input_hash: Mapped[str] = mapped_column(String(64))
    output_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True,
    )
    status: Mapped[str] = mapped_column(String(32))
    details: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )
    previous_event_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True,
    )
    event_hash: Mapped[str] = mapped_column(String(64))

    __table_args__ = (
        Index("ix_lineage_events_interaction_id", "interaction_id"),
        Index("ix_lineage_events_stage", "stage"),
        Index("ix_lineage_events_timestamp", "timestamp"),
    )

    def __repr__(self) -> str:
        return (
            f"<LineageEvent id={self.id!s} stage={self.stage!r} "
            f"seq={self.sequence_number}>"
        )


# ---------------------------------------------------------------------------
# lineage_nodes -- processing steps in the lineage graph
# ---------------------------------------------------------------------------

class LineageNode(Base):
    __tablename__ = "lineage_nodes"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    interaction_id: Mapped[str] = mapped_column(String(36))
    node_type: Mapped[str] = mapped_column(String(64))
    stage: Mapped[str] = mapped_column(String(64))
    label: Mapped[str] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(32))
    metadata_: Mapped[Optional[Any]] = mapped_column(
        "metadata_", JSON, nullable=True,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
    )

    __table_args__ = (
        Index("ix_lineage_nodes_interaction_id", "interaction_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<LineageNode id={self.id!s} stage={self.stage!r} "
            f"status={self.status!r}>"
        )


# ---------------------------------------------------------------------------
# lineage_edges -- directed relationships between lineage nodes
# ---------------------------------------------------------------------------

class LineageEdge(Base):
    __tablename__ = "lineage_edges"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    interaction_id: Mapped[str] = mapped_column(String(36))
    source_node_id: Mapped[str] = mapped_column(String(36))
    target_node_id: Mapped[str] = mapped_column(String(36))
    edge_type: Mapped[str] = mapped_column(String(64))
    metadata_: Mapped[Optional[Any]] = mapped_column(
        "metadata_", JSON, nullable=True,
    )

    __table_args__ = (
        Index("ix_lineage_edges_interaction_id", "interaction_id"),
        Index("ix_lineage_edges_source_node_id", "source_node_id"),
        Index("ix_lineage_edges_target_node_id", "target_node_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<LineageEdge id={self.id!s} "
            f"src={self.source_node_id!s} → tgt={self.target_node_id!s}>"
        )


# ---------------------------------------------------------------------------
# policy_simulations -- "what-if" simulation requests
# ---------------------------------------------------------------------------

class PolicySimulation(Base):
    __tablename__ = "policy_simulations"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(String(256))
    description: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
    )
    status: Mapped[str] = mapped_column(String(32), default="pending")
    proposed_policy: Mapped[Any] = mapped_column(JSON)
    filter_criteria: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )
    total_interactions: Mapped[int] = mapped_column(Integer, default=0)
    would_block: Mapped[int] = mapped_column(Integer, default=0)
    would_warn: Mapped[int] = mapped_column(Integer, default=0)
    would_allow: Mapped[int] = mapped_column(Integer, default=0)
    impact_percentage: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True,
    )
    error_message: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.datetime.now(datetime.UTC),
    )
    completed_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )

    __table_args__ = (
        Index("ix_policy_simulations_status", "status"),
        Index("ix_policy_simulations_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<PolicySimulation id={self.id!s} name={self.name!r} "
            f"status={self.status!r}>"
        )


# ---------------------------------------------------------------------------
# simulation_results -- per-interaction outcome within a simulation
# ---------------------------------------------------------------------------

class SimulationResult(Base):
    __tablename__ = "simulation_results"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )
    simulation_id: Mapped[str] = mapped_column(String(36))
    interaction_id: Mapped[str] = mapped_column(String(36))
    would_violate: Mapped[bool] = mapped_column(Boolean, default=False)
    action: Mapped[str] = mapped_column(String(32))
    violation_message: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
    )
    interaction_summary: Mapped[Optional[Any]] = mapped_column(
        JSON, nullable=True,
    )

    __table_args__ = (
        Index("ix_simulation_results_simulation_id", "simulation_id"),
        Index("ix_simulation_results_interaction_id", "interaction_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<SimulationResult id={self.id!s} "
            f"violate={self.would_violate} action={self.action!r}>"
        )
