"""AI Voice Calling & Sales Agent models (campaigns, contacts, call records, summaries)."""

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, IdMixin, TimestampMixin


class CallCampaign(Base, IdMixin, TimestampMixin):
    """Outbound AI telecalling campaign configuration."""

    __tablename__ = "call_campaigns"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    agent_id: Mapped[str] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="draft", index=True, nullable=False)
    schedule_config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    retry_policy: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    consent_required: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    allowed_destinations: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)


class CallContact(Base, IdMixin, TimestampMixin):
    """Contact list entry for outbound telecalling & follow-up rules."""

    __tablename__ = "call_contacts"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    campaign_id: Mapped[str | None] = mapped_column(
        ForeignKey("call_campaigns.id", ondelete="CASCADE"), index=True, nullable=True
    )
    phone_number: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(150), default="", nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    opt_out: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_outcome: Mapped[str | None] = mapped_column(String(80), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class CallRecord(Base, IdMixin, TimestampMixin):
    """Inbound or outbound telecalling call session record."""

    __tablename__ = "call_records"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    agent_id: Mapped[str | None] = mapped_column(
        ForeignKey("agents.id", ondelete="SET NULL"), index=True, nullable=True
    )
    campaign_id: Mapped[str | None] = mapped_column(
        ForeignKey("call_campaigns.id", ondelete="SET NULL"), index=True, nullable=True
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("call_contacts.id", ondelete="SET NULL"), nullable=True
    )
    direction: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="queued", index=True, nullable=False)
    caller_number: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    callee_number: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    provider: Mapped[str] = mapped_column(String(40), default="sip", nullable=False)
    external_call_id: Mapped[str | None] = mapped_column(String(120), index=True, nullable=True)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    billable_minutes: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    consent_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    recording_consent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    lead_status: Mapped[str] = mapped_column(String(40), default="new", nullable=False)
    intent: Mapped[str | None] = mapped_column(String(120), nullable=True)
    outcome: Mapped[str | None] = mapped_column(String(80), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CallSummary(Base, IdMixin, TimestampMixin):
    """AI-generated post-call summary, intent, action items, and lead qualification."""

    __tablename__ = "call_summaries"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    call_record_id: Mapped[str] = mapped_column(
        ForeignKey("call_records.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    summary_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    customer_intent: Mapped[str] = mapped_column(String(150), default="", nullable=False)
    key_points: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    customer_requirements: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    sentiment: Mapped[str] = mapped_column(String(40), default="neutral", nullable=False)
    action_items: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    follow_up_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    lead_qualification_result: Mapped[str] = mapped_column(
        String(60), default="unqualified", nullable=False
    )
