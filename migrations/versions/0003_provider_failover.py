"""Add ordered provider failover columns and provider_switch_logs table.

Revision ID: 0003_provider_failover
Revises: 0002_harden_rls
Create Date: 2027-01-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_provider_failover"
down_revision: str | None = "0002_harden_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "agent_configurations",
        sa.Column("stt_fallback_providers", sa.JSON(), nullable=False, server_default="[]"),
    )
    op.add_column(
        "agent_configurations",
        sa.Column("llm_fallback_providers", sa.JSON(), nullable=False, server_default="[]"),
    )
    op.add_column(
        "agent_configurations",
        sa.Column("tts_fallback_providers", sa.JSON(), nullable=False, server_default="[]"),
    )
    op.add_column(
        "agent_configurations",
        sa.Column("provider_timeout_seconds", sa.Float(), nullable=False, server_default="8.0"),
    )

    op.create_table(
        "provider_switch_logs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "organization_id",
            sa.String(length=36),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "agent_id",
            sa.String(length=36),
            sa.ForeignKey("agents.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "conversation_id",
            sa.String(length=36),
            sa.ForeignKey("conversations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("category", sa.String(length=20), nullable=False),
        sa.Column("from_provider", sa.String(length=60), nullable=False),
        sa.Column("to_provider", sa.String(length=60), nullable=False),
        sa.Column("reason", sa.String(length=255), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_provider_switch_logs_org", "provider_switch_logs", ["organization_id"]
    )
    op.create_index("ix_provider_switch_logs_cat", "provider_switch_logs", ["category"])

    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("ALTER TABLE provider_switch_logs ENABLE ROW LEVEL SECURITY")
        op.execute("ALTER TABLE provider_switch_logs FORCE ROW LEVEL SECURITY")
        op.execute(
            """
            CREATE POLICY tenant_isolation_provider_switch_logs ON provider_switch_logs
            USING (
                organization_id = NULLIF(current_setting('app.current_org_id', true), '')
            )
            WITH CHECK (
                organization_id = NULLIF(current_setting('app.current_org_id', true), '')
            )
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            "DROP POLICY IF EXISTS tenant_isolation_provider_switch_logs ON provider_switch_logs"
        )
    op.drop_index("ix_provider_switch_logs_cat", table_name="provider_switch_logs")
    op.drop_index("ix_provider_switch_logs_org", table_name="provider_switch_logs")
    op.drop_table("provider_switch_logs")
    op.drop_column("agent_configurations", "provider_timeout_seconds")
    op.drop_column("agent_configurations", "tts_fallback_providers")
    op.drop_column("agent_configurations", "llm_fallback_providers")
    op.drop_column("agent_configurations", "stt_fallback_providers")
