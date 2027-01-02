"""Harden PostgreSQL Row-Level Security with FORCE RLS and deny-when-unset policies.

Revision ID: 0002_harden_rls
Revises: 0001_initial_schema
Create Date: 2027-01-02
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002_harden_rls"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TENANT_SCOPED_TABLES: tuple[str, ...] = (
    "agents",
    "tools",
    "tool_execution_logs",
    "conversations",
    "knowledge_bases",
    "documents",
    "document_chunks",
    "api_keys",
    "integrations",
    "provider_configurations",
    "usage_events",
    "usage_aggregates",
    "subscriptions",
    "payments",
)


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    for table in TENANT_SCOPED_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
        op.execute(
            f"""
            CREATE POLICY tenant_isolation_{table} ON {table}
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
    if bind.dialect.name != "postgresql":
        return

    for table in TENANT_SCOPED_TABLES:
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
        op.execute(
            f"""
            CREATE POLICY tenant_isolation_{table} ON {table}
            USING (
                current_setting('app.current_org_id', true) IS NULL
                OR current_setting('app.current_org_id', true) = ''
                OR organization_id = current_setting('app.current_org_id', true)
            )
            """
        )
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
