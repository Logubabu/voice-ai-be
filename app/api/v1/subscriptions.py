"""Subscription plans and manual/automated subscription management endpoints."""

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext, get_auth_context, require_roles
from app.core.constants import EntitlementStatus, UserRole
from app.core.errors import NotFoundError
from app.database.session import get_db
from app.models.entitlements import SubscriptionPlan
from app.models.platform import Subscription
from app.services.audit_service import record_audit_event

router = APIRouter(prefix="/subscriptions", tags=["subscriptions"])


async def _get_org_subscription(db: AsyncSession, organization_id: str) -> Subscription:
    sub = (
        await db.execute(
            select(Subscription).where(Subscription.organization_id == organization_id)
        )
    ).scalar_one_or_none()
    if sub is None:
        raise NotFoundError("Subscription")
    return sub


class SubscriptionPlanCreateRequest(BaseModel):
    code: str = Field(min_length=2, max_length=60)
    name: str = Field(min_length=2, max_length=120)
    plan_type: str = "custom"
    billing_cycle: str = "monthly"
    validity_days: int = Field(default=30, ge=1, le=3650)
    included_categories: list[str] = Field(default_factory=list)
    included_features: list[str] = Field(default_factory=list)
    category_limits: dict[str, Any] = Field(default_factory=dict)
    max_concurrent_sessions: int = Field(default=5, ge=1)
    rate_limit_per_minute: int = Field(default=60, ge=1)
    price_minor: int = Field(default=0, ge=0)
    currency: str = "INR"


class SubscriptionPlanResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    code: str
    name: str
    plan_type: str
    billing_cycle: str
    validity_days: int
    included_categories: list[str]
    included_features: list[str]
    category_limits: dict[str, Any]
    max_concurrent_sessions: int
    rate_limit_per_minute: int
    price_minor: int
    currency: str
    is_active: bool


class ManualAssignSubscriptionRequest(BaseModel):
    plan_code: str = "custom"
    plan_type: str = "custom"
    billing_cycle: str = "monthly"
    validity_days: int = Field(default=30, ge=1, le=3650)
    included_categories: list[str] = Field(default_factory=list)
    category_quotas: dict[str, Any] = Field(default_factory=dict)
    monthly_minute_limit: int = Field(default=10_000, ge=0)
    max_agents: int = Field(default=25, ge=1)


class ExtendSubscriptionRequest(BaseModel):
    extra_days: int = Field(default=30, ge=1, le=3650)


class OrganizationSubscriptionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    organization_id: str
    plan_code: str
    plan_type: str
    billing_cycle: str
    status: str
    included_categories: list[str]
    category_quotas: dict[str, Any]
    monthly_minute_limit: int
    max_agents: int
    starts_at: datetime | None = None
    current_period_end: datetime | None = None


@router.get("/plans", response_model=list[SubscriptionPlanResponse])
async def list_plans(
    _ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> list[SubscriptionPlanResponse]:
    rows = (
        (await db.execute(select(SubscriptionPlan).where(SubscriptionPlan.is_active.is_(True))))
        .scalars()
        .all()
    )
    return [SubscriptionPlanResponse.model_validate(r) for r in rows]


@router.post("/plans", response_model=SubscriptionPlanResponse, status_code=201)
async def create_plan(
    payload: SubscriptionPlanCreateRequest,
    ctx: AuthContext = Depends(require_roles(UserRole.SUPER_ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> SubscriptionPlanResponse:
    plan = SubscriptionPlan(**payload.model_dump())
    db.add(plan)
    await record_audit_event(
        db,
        action="subscription_plan.create",
        resource_type="subscription_plan",
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        details={"code": plan.code},
    )
    await db.commit()
    await db.refresh(plan)
    return SubscriptionPlanResponse.model_validate(plan)


@router.get("/current", response_model=OrganizationSubscriptionResponse | None)
async def get_current_subscription(
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> OrganizationSubscriptionResponse | None:
    sub = (
        await db.execute(
            select(Subscription).where(Subscription.organization_id == ctx.organization.id)
        )
    ).scalar_one_or_none()
    if sub is None:
        return None
    return OrganizationSubscriptionResponse.model_validate(sub)


@router.post("/assign", response_model=OrganizationSubscriptionResponse)
async def assign_subscription_manually(
    payload: ManualAssignSubscriptionRequest,
    ctx: AuthContext = Depends(require_roles(UserRole.SUPER_ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> OrganizationSubscriptionResponse:
    """Manually assign a subscription (works with PAYMENT_ENABLED=false)."""
    now = datetime.now(UTC)
    sub = (
        await db.execute(
            select(Subscription).where(Subscription.organization_id == ctx.organization.id)
        )
    ).scalar_one_or_none()
    if sub is None:
        sub = Subscription(organization_id=ctx.organization.id)
        db.add(sub)
    sub.plan_code = payload.plan_code
    sub.plan_type = payload.plan_type
    sub.billing_cycle = payload.billing_cycle
    sub.status = EntitlementStatus.ACTIVE
    sub.included_categories = payload.included_categories
    sub.category_quotas = payload.category_quotas
    sub.monthly_minute_limit = payload.monthly_minute_limit
    sub.max_agents = payload.max_agents
    sub.assigned_by_user_id = ctx.user_id
    sub.starts_at = now
    sub.current_period_end = now + timedelta(days=payload.validity_days)
    await record_audit_event(
        db,
        action="subscription.assign",
        resource_type="subscription",
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        details={"plan_code": payload.plan_code, "categories": payload.included_categories},
    )
    await db.commit()
    await db.refresh(sub)
    return OrganizationSubscriptionResponse.model_validate(sub)


@router.post("/extend", response_model=OrganizationSubscriptionResponse)
async def extend_subscription(
    payload: ExtendSubscriptionRequest,
    ctx: AuthContext = Depends(require_roles(UserRole.SUPER_ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> OrganizationSubscriptionResponse:
    sub = await _get_org_subscription(db, ctx.organization.id)
    base_dt = sub.current_period_end or datetime.now(UTC)
    if base_dt.replace(tzinfo=UTC) < datetime.now(UTC):
        base_dt = datetime.now(UTC)
    sub.current_period_end = base_dt + timedelta(days=payload.extra_days)
    sub.status = EntitlementStatus.ACTIVE
    await db.commit()
    await db.refresh(sub)
    return OrganizationSubscriptionResponse.model_validate(sub)


@router.post("/suspend", response_model=OrganizationSubscriptionResponse)
async def suspend_subscription(
    ctx: AuthContext = Depends(require_roles(UserRole.SUPER_ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> OrganizationSubscriptionResponse:
    sub = await _get_org_subscription(db, ctx.organization.id)
    sub.status = EntitlementStatus.SUSPENDED
    await db.commit()
    await db.refresh(sub)
    return OrganizationSubscriptionResponse.model_validate(sub)


@router.post("/reactivate", response_model=OrganizationSubscriptionResponse)
async def reactivate_subscription(
    ctx: AuthContext = Depends(require_roles(UserRole.SUPER_ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> OrganizationSubscriptionResponse:
    sub = await _get_org_subscription(db, ctx.organization.id)
    sub.status = EntitlementStatus.ACTIVE
    await db.commit()
    await db.refresh(sub)
    return OrganizationSubscriptionResponse.model_validate(sub)
