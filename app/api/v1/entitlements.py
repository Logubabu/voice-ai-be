"""Feature permissions and granular entitlement management endpoints."""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext, get_auth_context, require_roles
from app.core.constants import ALL_FEATURE_CODES, EntitlementStatus, UserRole
from app.core.errors import NotFoundError
from app.database.session import get_db
from app.models.entitlements import EntitlementAssignment, FeaturePermission
from app.services.audit_service import record_audit_event

router = APIRouter(prefix="/entitlements", tags=["entitlements"])


class FeaturePermissionItem(BaseModel):
    feature_code: str
    is_enabled: bool


class UserPermissionsUpdateRequest(BaseModel):
    permissions: list[FeaturePermissionItem]


class EntitlementAssignmentCreateRequest(BaseModel):
    user_id: str | None = None
    agent_id: str | None = None
    feature_code: str
    starts_at: datetime | None = None
    expires_at: datetime | None = None
    usage_allowance: float | None = Field(default=None, ge=0)
    usage_reset_period: str = "monthly"
    max_concurrent_sessions: int = Field(default=5, ge=1, le=500)
    request_rate_limit: int = Field(default=60, ge=1, le=5000)
    constraints_json: dict[str, Any] = Field(default_factory=dict)


class EntitlementAssignmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    organization_id: str
    user_id: str | None = None
    agent_id: str | None = None
    feature_code: str
    status: str
    starts_at: datetime | None = None
    expires_at: datetime | None = None
    usage_allowance: float | None = None
    usage_consumed: float
    usage_reset_period: str
    max_concurrent_sessions: int
    request_rate_limit: int
    constraints_json: dict[str, Any]


@router.get("/features")
async def list_feature_catalog(
    _ctx: AuthContext = Depends(get_auth_context),
) -> list[dict[str, str]]:
    """Return all assignable platform feature codes."""
    return [
        {"code": code, "label": code.replace(".", " — ").replace("_", " ").title()}
        for code in ALL_FEATURE_CODES
    ]


@router.get("/users/{user_id}/permissions", response_model=list[FeaturePermissionItem])
async def get_user_feature_permissions(
    user_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> list[FeaturePermissionItem]:
    rows = (
        (
            await db.execute(
                select(FeaturePermission).where(
                    FeaturePermission.organization_id == ctx.organization.id,
                    FeaturePermission.user_id == user_id,
                )
            )
        )
        .scalars()
        .all()
    )
    existing = {r.feature_code: r.is_enabled for r in rows}
    return [
        FeaturePermissionItem(feature_code=code, is_enabled=existing.get(code, True))
        for code in ALL_FEATURE_CODES
    ]


@router.put("/users/{user_id}/permissions", response_model=list[FeaturePermissionItem])
async def set_user_feature_permissions(
    user_id: str,
    payload: UserPermissionsUpdateRequest,
    ctx: AuthContext = Depends(require_roles(UserRole.ADMIN, UserRole.CLIENT)),
    db: AsyncSession = Depends(get_db),
) -> list[FeaturePermissionItem]:
    for item in payload.permissions:
        row = (
            await db.execute(
                select(FeaturePermission).where(
                    FeaturePermission.organization_id == ctx.organization.id,
                    FeaturePermission.user_id == user_id,
                    FeaturePermission.feature_code == item.feature_code,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            row = FeaturePermission(
                organization_id=ctx.organization.id,
                user_id=user_id,
                feature_code=item.feature_code,
                is_enabled=item.is_enabled,
                assigned_by_user_id=ctx.user_id,
            )
            db.add(row)
        else:
            row.is_enabled = item.is_enabled
            row.assigned_by_user_id = ctx.user_id
    await record_audit_event(
        db,
        action="entitlement.permissions.update",
        resource_type="user",
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        resource_id=user_id,
    )
    await db.commit()
    return await get_user_feature_permissions(user_id, ctx, db)


@router.get("/assignments", response_model=list[EntitlementAssignmentResponse])
async def list_entitlement_assignments(
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> list[EntitlementAssignmentResponse]:
    rows = (
        (
            await db.execute(
                select(EntitlementAssignment)
                .where(EntitlementAssignment.organization_id == ctx.organization.id)
                .order_by(EntitlementAssignment.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    return [EntitlementAssignmentResponse.model_validate(r) for r in rows]


@router.post("/assignments", response_model=EntitlementAssignmentResponse, status_code=201)
async def create_entitlement_assignment(
    payload: EntitlementAssignmentCreateRequest,
    ctx: AuthContext = Depends(require_roles(UserRole.ADMIN, UserRole.CLIENT)),
    db: AsyncSession = Depends(get_db),
) -> EntitlementAssignmentResponse:
    ent = EntitlementAssignment(
        organization_id=ctx.organization.id,
        user_id=payload.user_id,
        agent_id=payload.agent_id,
        feature_code=payload.feature_code,
        status=EntitlementStatus.ACTIVE,
        starts_at=payload.starts_at,
        expires_at=payload.expires_at,
        usage_allowance=payload.usage_allowance,
        usage_reset_period=payload.usage_reset_period,
        max_concurrent_sessions=payload.max_concurrent_sessions,
        request_rate_limit=payload.request_rate_limit,
        constraints_json=payload.constraints_json,
    )
    db.add(ent)
    await db.commit()
    await db.refresh(ent)
    return EntitlementAssignmentResponse.model_validate(ent)


@router.post("/assignments/{assignment_id}/revoke", response_model=EntitlementAssignmentResponse)
async def revoke_entitlement_assignment(
    assignment_id: str,
    ctx: AuthContext = Depends(require_roles(UserRole.ADMIN, UserRole.CLIENT)),
    db: AsyncSession = Depends(get_db),
) -> EntitlementAssignmentResponse:
    ent = (
        await db.execute(
            select(EntitlementAssignment).where(
                EntitlementAssignment.id == assignment_id,
                EntitlementAssignment.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if ent is None:
        raise NotFoundError("Entitlement assignment")
    ent.status = EntitlementStatus.REVOKED
    await db.commit()
    await db.refresh(ent)
    return EntitlementAssignmentResponse.model_validate(ent)
