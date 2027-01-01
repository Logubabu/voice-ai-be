"""Entitlements, feature permissions, subscription plans, and 4-category usage metering models."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, IdMixin, TimestampMixin


class ApiKeyAccessLog(Base, IdMixin, TimestampMixin):
    """Audit trail of API-key authentication attempts and operations."""

    __tablename__ = "api_key_access_logs"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    api_key_id: Mapped[str] = mapped_column(
        ForeignKey("api_keys.id", ondelete="CASCADE"), index=True, nullable=False
    )
    feature_code: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    endpoint: Mapped[str] = mapped_column(String(200), nullable=False)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False)
    allowed: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    reason: Mapped[str | None] = mapped_column(String(200), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)


class FeaturePermission(Base, IdMixin, TimestampMixin):
    """Per-user feature permission matrix stored in database."""

    __tablename__ = "feature_permissions"
    __table_args__ = (
        UniqueConstraint("organization_id", "user_id", "feature_code", name="uq_org_user_feature"),
    )

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    feature_code: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    assigned_by_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )


class SubscriptionPlan(Base, IdMixin, TimestampMixin):
    """Configurable subscription plans supporting any combination of usage categories."""

    __tablename__ = "subscription_plans"

    code: Mapped[str] = mapped_column(String(60), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    plan_type: Mapped[str] = mapped_column(String(30), default="custom", nullable=False)
    billing_cycle: Mapped[str] = mapped_column(String(30), default="monthly", nullable=False)
    validity_days: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    included_categories: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    included_features: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    category_limits: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    max_concurrent_sessions: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    rate_limit_per_minute: Mapped[int] = mapped_column(Integer, default=60, nullable=False)
    price_minor: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    currency: Mapped[str] = mapped_column(String(10), default="INR", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class EntitlementAssignment(Base, IdMixin, TimestampMixin):
    """Granular entitlement assignment with expiry, concurrency, and category constraints."""

    __tablename__ = "entitlement_assignments"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=True
    )
    agent_id: Mapped[str | None] = mapped_column(
        ForeignKey("agents.id", ondelete="SET NULL"), index=True, nullable=True
    )
    feature_code: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="active", index=True, nullable=False)
    starts_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    usage_allowance: Mapped[float | None] = mapped_column(Float, nullable=True)
    usage_consumed: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    usage_reset_period: Mapped[str] = mapped_column(String(30), default="monthly", nullable=False)
    max_concurrent_sessions: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    request_rate_limit: Mapped[int] = mapped_column(Integer, default=60, nullable=False)
    constraints_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class UsageEvent(Base, IdMixin, TimestampMixin):
    """Immutable, idempotent usage event across the 4 independent categories."""

    __tablename__ = "usage_events"
    __table_args__ = (
        UniqueConstraint("organization_id", "idempotency_key", name="uq_usage_idempotency"),
    )

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True
    )
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL"), index=True, nullable=True
    )
    agent_id: Mapped[str | None] = mapped_column(
        ForeignKey("agents.id", ondelete="SET NULL"), index=True, nullable=True
    )
    session_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    category: Mapped[str] = mapped_column(String(40), index=True, nullable=False)
    operation: Mapped[str] = mapped_column(String(80), nullable=False)
    provider: Mapped[str] = mapped_column(String(60), default="local", nullable=False)
    model: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    quantity: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    unit: Mapped[str] = mapped_column(String(40), nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    characters_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="success", nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(120), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class UsageAggregate(Base, IdMixin, TimestampMixin):
    """Pre-aggregated usage rollups per period for fast dashboard and quota checks."""

    __tablename__ = "usage_aggregates"
    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "user_id",
            "api_key_id",
            "category",
            "period_key",
            name="uq_usage_aggregate_bucket",
        ),
    )

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True
    )
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL"), index=True, nullable=True
    )
    category: Mapped[str] = mapped_column(String(40), index=True, nullable=False)
    period_key: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    total_quantity: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_requests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_requests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_characters: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    unit: Mapped[str] = mapped_column(String(40), default="units", nullable=False)


class SystemSetting(Base, IdMixin, TimestampMixin):
    """Global or organization-level platform configuration key-value store."""

    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(120), unique=True, index=True, nullable=False)
    value_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    description: Mapped[str] = mapped_column(String(255), default="", nullable=False)
