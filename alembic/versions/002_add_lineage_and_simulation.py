"""Add lineage tracking and policy simulation tables.

Revision ID: 002
Revises: 001
Create Date: 2026-03-05 00:00:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "002"
down_revision = "001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # --- lineage_events ---
    op.create_table(
        "lineage_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("interaction_id", sa.String(36), nullable=False),
        sa.Column("stage", sa.String(64), nullable=False),
        sa.Column("sequence_number", sa.Integer, nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_ms", sa.Integer, nullable=True),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("output_hash", sa.String(64), nullable=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("details", sa.JSON, nullable=True),
        sa.Column("previous_event_hash", sa.String(64), nullable=True),
        sa.Column("event_hash", sa.String(64), nullable=False),
    )
    op.create_index("ix_lineage_events_interaction_id", "lineage_events", ["interaction_id"])
    op.create_index("ix_lineage_events_stage", "lineage_events", ["stage"])
    op.create_index("ix_lineage_events_timestamp", "lineage_events", ["timestamp"])

    # --- lineage_nodes ---
    op.create_table(
        "lineage_nodes",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("interaction_id", sa.String(36), nullable=False),
        sa.Column("node_type", sa.String(64), nullable=False),
        sa.Column("stage", sa.String(64), nullable=False),
        sa.Column("label", sa.String(256), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("metadata_", sa.JSON, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_lineage_nodes_interaction_id", "lineage_nodes", ["interaction_id"])

    # --- lineage_edges ---
    op.create_table(
        "lineage_edges",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("interaction_id", sa.String(36), nullable=False),
        sa.Column("source_node_id", sa.String(36), nullable=False),
        sa.Column("target_node_id", sa.String(36), nullable=False),
        sa.Column("edge_type", sa.String(64), nullable=False),
        sa.Column("metadata_", sa.JSON, nullable=True),
    )
    op.create_index("ix_lineage_edges_interaction_id", "lineage_edges", ["interaction_id"])
    op.create_index("ix_lineage_edges_source_node_id", "lineage_edges", ["source_node_id"])
    op.create_index("ix_lineage_edges_target_node_id", "lineage_edges", ["target_node_id"])

    # --- policy_simulations ---
    op.create_table(
        "policy_simulations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("description", sa.Text, nullable=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("proposed_policy", sa.JSON, nullable=False),
        sa.Column("filter_criteria", sa.JSON, nullable=True),
        sa.Column("total_interactions", sa.Integer, server_default="0"),
        sa.Column("would_block", sa.Integer, server_default="0"),
        sa.Column("would_warn", sa.Integer, server_default="0"),
        sa.Column("would_allow", sa.Integer, server_default="0"),
        sa.Column("impact_percentage", sa.Float, nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_policy_simulations_status", "policy_simulations", ["status"])
    op.create_index("ix_policy_simulations_created_at", "policy_simulations", ["created_at"])

    # --- simulation_results ---
    op.create_table(
        "simulation_results",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("simulation_id", sa.String(36), nullable=False),
        sa.Column("interaction_id", sa.String(36), nullable=False),
        sa.Column("would_violate", sa.Boolean, server_default=sa.false_()),
        sa.Column("action", sa.String(32), nullable=False),
        sa.Column("violation_message", sa.Text, nullable=True),
        sa.Column("interaction_summary", sa.JSON, nullable=True),
    )
    op.create_index("ix_simulation_results_simulation_id", "simulation_results", ["simulation_id"])
    op.create_index("ix_simulation_results_interaction_id", "simulation_results", ["interaction_id"])


def downgrade() -> None:
    op.drop_table("simulation_results")
    op.drop_table("policy_simulations")
    op.drop_table("lineage_edges")
    op.drop_table("lineage_nodes")
    op.drop_table("lineage_events")
