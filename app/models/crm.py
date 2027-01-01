"""CRM contact synchronization and appointment booking models."""

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, IdMixin, TimestampMixin


class CrmContact(Base, IdMixin, TimestampMixin):
    """Unified CRM contact synced with Twenty CRM, SuiteCRM, EspoCRM, or local store."""

    __tablename__ = "crm_contacts"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    crm_provider: Mapped[str] = mapped_column(String(40), default="local", nullable=False)
    external_id: Mapped[str | None] = mapped_column(String(120), index=True, nullable=True)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), index=True, nullable=True)
    phone: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    company: Mapped[str | None] = mapped_column(String(150), nullable=True)
    lead_status: Mapped[str] = mapped_column(String(40), default="new", nullable=False)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class Appointment(Base, IdMixin, TimestampMixin):
    """Scheduled appointments with calendar provider abstraction."""

    __tablename__ = "appointments"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    agent_id: Mapped[str | None] = mapped_column(
        ForeignKey("agents.id", ondelete="SET NULL"), nullable=True
    )
    contact_id: Mapped[str | None] = mapped_column(
        ForeignKey("crm_contacts.id", ondelete="SET NULL"), nullable=True
    )
    call_record_id: Mapped[str | None] = mapped_column(
        ForeignKey("call_records.id", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    start_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    end_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), default="UTC", nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="scheduled", index=True, nullable=False)
    calendar_provider: Mapped[str] = mapped_column(String(40), default="local", nullable=False)
    external_event_id: Mapped[str | None] = mapped_column(String(150), nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
