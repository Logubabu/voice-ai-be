"""Voice Bridge multilingual business profile models."""

from typing import Any

from sqlalchemy import JSON, Boolean, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, IdMixin, TimestampMixin


class BusinessProfile(Base, IdMixin, TimestampMixin):
    """Isolated per-business Voice Bridge configuration."""

    __tablename__ = "business_profiles"

    organization_id: Mapped[str] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    agent_id: Mapped[str | None] = mapped_column(
        ForeignKey("agents.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    agent_identity: Mapped[str] = mapped_column(
        String(150), default="Mithra Assistant", nullable=False
    )
    welcome_message: Mapped[str] = mapped_column(
        Text, default="Hello! How can I assist you today?", nullable=False
    )
    system_prompt: Mapped[str] = mapped_column(Text, default="", nullable=False)
    supported_languages: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    voice_by_language: Mapped[dict[str, str]] = mapped_column(JSON, default=dict, nullable=False)
    business_hours: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    routing_rules: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    appointment_rules: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    crm_config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    tool_permissions: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
