"""4-category usage metering & dashboard reporting endpoints."""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext, get_auth_context
from app.database.session import get_db
from app.models.entitlements import UsageEvent
from app.services.usage_service import UsageMeteringService

router = APIRouter(prefix="/usage", tags=["usage"])


class UsageEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    category: str
    operation: str
    provider: str
    model: str
    quantity: float
    unit: str
    input_tokens: int
    output_tokens: int
    characters_count: int
    duration_seconds: float
    status: str
    user_id: str | None = None
    api_key_id: str | None = None
    agent_id: str | None = None
    created_at: datetime


@router.get("/dashboard")
async def get_usage_dashboard(
    period_key: str | None = Query(default=None),
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return aggregated usage across Telecalling, STT, Embedding, LLM, and TTS."""
    return await UsageMeteringService.get_dashboard_summary(
        db, ctx.organization.id, period_key=period_key
    )


@router.get("/events", response_model=list[UsageEventResponse])
async def list_usage_events(
    category: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> list[UsageEventResponse]:
    stmt = select(UsageEvent).where(UsageEvent.organization_id == ctx.organization.id)
    if category:
        stmt = stmt.where(UsageEvent.category == category)
    rows = (
        (await db.execute(stmt.order_by(UsageEvent.created_at.desc()).limit(limit))).scalars().all()
    )
    return [UsageEventResponse.model_validate(r) for r in rows]
