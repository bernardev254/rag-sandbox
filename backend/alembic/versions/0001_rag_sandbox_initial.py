"""RAG Sandbox initial schema.

Revision ID: 0001_rag_sandbox_initial
Revises:
Create Date: 2026-12-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_rag_sandbox_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "rag_sandbox_experiments",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("owner_id", sa.String(255), nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deletion_status", sa.String(32), nullable=False, server_default="active"),
        sa.Column("deletion_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_rag_sandbox_experiments_owner_id", "rag_sandbox_experiments", ["owner_id"])
    op.create_index("ix_rag_sandbox_experiments_deleted_at", "rag_sandbox_experiments", ["deleted_at"])
    op.create_index(
        "ix_rag_sandbox_experiments_deletion_status", "rag_sandbox_experiments", ["deletion_status"]
    )
    op.create_table(
        "rag_sandbox_documents",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("experiment_id", sa.Uuid(as_uuid=True), sa.ForeignKey("rag_sandbox_experiments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("owner_id", sa.String(255), nullable=False),
        sa.Column("filename", sa.String(512), nullable=False),
        sa.Column("content_type", sa.String(128), nullable=True),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("source", sa.String(1024), nullable=False),
        sa.Column("source_type", sa.String(32), nullable=False),
        sa.Column("title", sa.String(512), nullable=False),
        sa.Column("jurisdiction", sa.String(128), nullable=True),
        sa.Column("storage_key", sa.String(1024), nullable=False),
        sa.Column("normalized_storage_key", sa.String(1024), nullable=True),
        sa.Column("extraction_status", sa.String(32), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column("extracted_char_count", sa.Integer(), nullable=False),
        sa.Column("normalized_excerpt", sa.Text(), nullable=True),
        sa.Column("error_detail", sa.Text(), nullable=True),
        sa.Column("document_metadata", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    for column in ("experiment_id", "owner_id", "sha256"):
        op.create_index(f"ix_rag_sandbox_documents_{column}", "rag_sandbox_documents", [column])
    op.create_table(
        "rag_sandbox_runs",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("experiment_id", sa.Uuid(as_uuid=True), sa.ForeignKey("rag_sandbox_experiments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("owner_id", sa.String(255), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("config", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("config_fingerprint", sa.String(128), nullable=True),
        sa.Column("input_refs", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("result_summary", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("artifact_refs", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("error_detail", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    for column in ("experiment_id", "owner_id", "stage", "status", "config_fingerprint"):
        op.create_index(f"ix_rag_sandbox_runs_{column}", "rag_sandbox_runs", [column])


def downgrade() -> None:
    op.drop_table("rag_sandbox_runs")
    op.drop_table("rag_sandbox_documents")
    op.drop_table("rag_sandbox_experiments")
