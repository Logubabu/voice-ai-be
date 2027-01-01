"""Uptime Intelligence models: website/API monitoring, incidents, status pages, notifications."""

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, IdMixin, TimestampMixin


class MonitoredService(Base, IdMixin, TimestampMixin):
    """Registered website or API endpoint monitored by Uptime Intelligence."""

    __tablename__ = "monitored_services"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    service_type: Mapped[str] = mapped_column(String(20), default="website", nullable=False)
    target_url: Mapped[str] = mapped_column(String(500), nullable=False)
    http_method: Mapped[str] = mapped_column(String(10), default="GET", nullable=False)
    encrypted_headers: Mapped[str | None] = mapped_column(Text, nullable=True)
    encrypted_auth: Mapped[str | None] = mapped_column(Text, nullable=True)
    request_body: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_status: Mapped[int] = mapped_column(Integer, default=200, nullable=False)
    expected_body_contains: Mapped[str | None] = mapped_column(String(255), nullable=True)
    timeout_seconds: Mapped[int] = mapped_column(Integer, default=10, nullable=False)
    interval_seconds: Mapped[int] = mapped_column(Integer, default=60, nullable=False)
    failure_threshold: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_status: Mapped[str] = mapped_column(String(30), default="unknown", nullable=False)
    last_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ssl_expiry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    uptime_percentage: Mapped[float] = mapped_column(Float, default=100.0, nullable=False)


class MonitoringResult(Base, IdMixin, TimestampMixin):
    """Individual probe execution result."""

    __tablename__ = "monitoring_results"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    service_id: Mapped[str] = mapped_column(
        ForeignKey("monitored_services.id", ondelete="CASCADE"), index=True, nullable=False
    )
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    http_status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    response_time_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    dns_resolved: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    ssl_valid: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    ssl_days_remaining: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)


class Incident(Base, IdMixin, TimestampMixin):
    """Detected outage or latency incident with AI root-cause investigation."""

    __tablename__ = "incidents"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    service_id: Mapped[str] = mapped_column(
        ForeignKey("monitored_services.id", ondelete="CASCADE"), index=True, nullable=False
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="open", index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(20), default="major", nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ai_analysis_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class IncidentUpdate(Base, IdMixin, TimestampMixin):
    """Timeline updates posted to an incident."""

    __tablename__ = "incident_updates"

    incident_id: Mapped[str] = mapped_column(
        ForeignKey("incidents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_by_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )


class StatusPage(Base, IdMixin, TimestampMixin):
    """Public or private status page."""

    __tablename__ = "status_pages"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    slug: Mapped[str] = mapped_column(String(160), unique=True, index=True, nullable=False)
    is_public: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    service_ids: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    maintenance_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class NotificationChannel(Base, IdMixin, TimestampMixin):
    """Email or webhook alert channel."""

    __tablename__ = "notification_channels"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    channel_type: Mapped[str] = mapped_column(String(30), nullable=False)
    encrypted_config: Mapped[str] = mapped_column(Text, nullable=False)
    events: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class NotificationDelivery(Base, IdMixin, TimestampMixin):
    """Delivery history for uptime alerts."""

    __tablename__ = "notification_deliveries"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    channel_id: Mapped[str] = mapped_column(
        ForeignKey("notification_channels.id", ondelete="CASCADE"), index=True, nullable=False
    )
    incident_id: Mapped[str | None] = mapped_column(
        ForeignKey("incidents.id", ondelete="SET NULL"), nullable=True
    )
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    response_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(400), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
