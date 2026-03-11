"""Initial schema — all AegisGate tables.

Revision ID: 001
Revises:
Create Date: 2025-03-01 00:00:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # --- interactions ---
    op.create_table(
        "interactions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("request_id", sa.String(64), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_identity_hash", sa.String(64), nullable=False),
        sa.Column("client_ip_hash", sa.String(64), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("endpoint", sa.String(256), nullable=False),
        sa.Column("prompt_hash", sa.String(64), nullable=False),
        sa.Column("prompt_token_count", sa.Integer, nullable=False),
        sa.Column("response_hash", sa.String(64), nullable=True),
        sa.Column("response_token_count", sa.Integer, nullable=True),
        sa.Column("total_tokens", sa.Integer, nullable=True),
        sa.Column("latency_ms", sa.Integer, nullable=True),
        sa.Column("status_code", sa.Integer, nullable=False),
        sa.Column("pii_detected", sa.Boolean, default=False),
        sa.Column("pii_types_found", sa.JSON, nullable=True),
        sa.Column("pii_action_taken", sa.String(32), nullable=True),
        sa.Column("prompt_categories", sa.JSON, nullable=True),
        sa.Column("prompt_risk_score", sa.Float, nullable=True),
        sa.Column("injection_detected", sa.Boolean, default=False),
        sa.Column("injection_patterns", sa.JSON, nullable=True),
        sa.Column("injection_action_taken", sa.String(32), nullable=True),
        sa.Column("is_shadow_ai", sa.Boolean, default=False),
        sa.Column("policy_violations", sa.JSON, nullable=True),
        sa.Column("policy_action_taken", sa.String(32), nullable=True),
        sa.Column("risk_classification", sa.String(32), default="low"),
        sa.Column("metadata_", sa.JSON, nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
    )
    op.create_index("ix_interactions_timestamp", "interactions", ["timestamp"])
    op.create_index("ix_interactions_provider", "interactions", ["provider"])
    op.create_index("ix_interactions_model", "interactions", ["model"])
    op.create_index("ix_interactions_risk_classification", "interactions", ["risk_classification"])
    op.create_index("ix_interactions_pii_detected", "interactions", ["pii_detected"])
    op.create_index("ix_interactions_user_identity_hash", "interactions", ["user_identity_hash"])
    op.create_index("ix_interactions_injection_detected", "interactions", ["injection_detected"])
    op.create_index("ix_interactions_is_shadow_ai", "interactions", ["is_shadow_ai"])

    # --- policies ---
    op.create_table(
        "policies",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(256), unique=True, nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("rule_type", sa.String(64), nullable=False),
        sa.Column("rule_config", sa.JSON, nullable=False),
        sa.Column("action", sa.String(32), nullable=False),
        sa.Column("enabled", sa.Boolean, default=True),
        sa.Column("priority", sa.Integer, default=100),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    # --- api_keys ---
    op.create_table(
        "api_keys",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("key_hash", sa.String(64), unique=True, nullable=False),
        sa.Column("key_prefix", sa.String(8), nullable=False),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("scopes", sa.JSON, nullable=False),
        sa.Column("rate_limit_override", sa.Integer, nullable=True),
        sa.Column("is_active", sa.Boolean, default=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )

    # --- audit_events ---
    op.create_table(
        "audit_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event_type", sa.String(64), nullable=False),
        sa.Column("actor", sa.String(256), nullable=False),
        sa.Column("details", sa.JSON, nullable=False),
        sa.Column("ip_address_hash", sa.String(64), nullable=False),
    )
    op.create_index("ix_audit_events_timestamp", "audit_events", ["timestamp"])

    # --- ai_inventory ---
    op.create_table(
        "ai_inventory",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("model_family", sa.String(64), nullable=True),
        sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("total_requests", sa.Integer, default=0),
        sa.Column("total_tokens", sa.BigInteger, default=0),
        sa.Column("unique_users", sa.Integer, default=0),
        sa.Column("risk_tier", sa.String(32), default="unassessed"),
        sa.Column("data_categories_seen", sa.JSON, nullable=True),
        sa.Column("deployment_status", sa.String(32), default="active"),
        sa.Column("owner", sa.String(256), nullable=True),
        sa.Column("purpose", sa.Text, nullable=True),
        sa.Column("review_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("regulatory_flags", sa.JSON, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("metadata_", sa.JSON, nullable=True),
    )
    op.create_index("ix_ai_inventory_provider", "ai_inventory", ["provider"])

    # --- shadow_ai_events ---
    op.create_table(
        "shadow_ai_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("detection_method", sa.String(64), nullable=False),
        sa.Column("target_domain", sa.String(256), nullable=False),
        sa.Column("target_provider", sa.String(128), nullable=True),
        sa.Column("user_identity_hash", sa.String(64), nullable=False),
        sa.Column("client_ip_hash", sa.String(64), nullable=False),
        sa.Column("request_path", sa.String(512), nullable=True),
        sa.Column("action_taken", sa.String(32), nullable=False),
        sa.Column("is_resolved", sa.Boolean, default=False),
        sa.Column("resolved_by", sa.String(256), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("notes", sa.Text, nullable=True),
    )
    op.create_index("ix_shadow_ai_events_timestamp", "shadow_ai_events", ["timestamp"])


def downgrade() -> None:
    op.drop_table("shadow_ai_events")
    op.drop_table("ai_inventory")
    op.drop_table("audit_events")
    op.drop_table("api_keys")
    op.drop_table("policies")
    op.drop_table("interactions")
