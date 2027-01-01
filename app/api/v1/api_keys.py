"""Prefix-indexed SHA-256 API key management endpoints."""

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext, get_auth_context, require_roles
from app.core.constants import EntitlementStatus, UserRole
from app.core.errors import NotFoundError
from app.core.security import generate_api_key
from app.database.session import get_db
from app.models.entitlements import ApiKeyAccessLog
from app.models.platform import ApiKey
from app.schemas.platform import (
    ApiKeyAccessLogResponse,
    ApiKeyCreatedResponse,
    ApiKeyCreateRequest,
    ApiKeyResponse,
    ApiKeyUpdateRequest,
)
from app.services.audit_service import record_audit_event

router = APIRouter(prefix="/api-keys", tags=["api-keys"])


async def _get_org_api_key(db: AsyncSession, key_id: str, organization_id: str) -> ApiKey:
    key = (
        await db.execute(
            select(ApiKey).where(ApiKey.id == key_id, ApiKey.organization_id == organization_id)
        )
    ).scalar_one_or_none()
    if key is None:
        raise NotFoundError("API key")
    return key


@router.get("/", response_model=list[ApiKeyResponse])
async def list_api_keys(
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> list[ApiKeyResponse]:
    rows = (
        (
            await db.execute(
                select(ApiKey)
                .where(ApiKey.organization_id == ctx.organization.id)
                .order_by(ApiKey.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    return [ApiKeyResponse.model_validate(r) for r in rows]


@router.post("/", response_model=ApiKeyCreatedResponse, status_code=201)
async def create_api_key(
    payload: ApiKeyCreateRequest,
    ctx: AuthContext = Depends(require_roles(UserRole.ADMIN, UserRole.CLIENT)),
    db: AsyncSession = Depends(get_db),
) -> ApiKeyCreatedResponse:
    """Create a new API key; plaintext value is returned ONLY once."""
    plaintext, prefix, key_hash = generate_api_key()
    expires_at = (
        datetime.now(UTC) + timedelta(days=payload.expires_in_days)
        if payload.expires_in_days
        else None
    )
    key = ApiKey(
        organization_id=ctx.organization.id,
        created_by_user_id=ctx.user_id,
        assigned_user_id=payload.assigned_user_id,
        assigned_agent_id=payload.assigned_agent_id,
        subscription_id=payload.subscription_id,
        name=payload.name.strip(),
        key_prefix=prefix,
        key_hash=key_hash,
        scopes=payload.scopes,
        status=EntitlementStatus.ACTIVE,
        rate_limit_per_minute=payload.rate_limit_per_minute,
        usage_limit=payload.usage_limit,
        expires_at=expires_at,
    )
    db.add(key)
    await record_audit_event(
        db,
        action="api_key.create",
        resource_type="api_key",
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        details={"name": key.name, "prefix": prefix},
    )
    await db.commit()
    base = ApiKeyResponse.model_validate(key).model_dump()
    return ApiKeyCreatedResponse(**base, api_key=plaintext)


@router.patch("/{key_id}", response_model=ApiKeyResponse)
async def update_api_key(
    key_id: str,
    payload: ApiKeyUpdateRequest,
    ctx: AuthContext = Depends(require_roles(UserRole.ADMIN, UserRole.CLIENT)),
    db: AsyncSession = Depends(get_db),
) -> ApiKeyResponse:
    key = await _get_org_api_key(db, key_id, ctx.organization.id)
    if payload.name is not None:
        key.name = payload.name.strip()
    if payload.scopes is not None:
        key.scopes = payload.scopes
    if payload.assigned_user_id is not None:
        key.assigned_user_id = payload.assigned_user_id
    if payload.assigned_agent_id is not None:
        key.assigned_agent_id = payload.assigned_agent_id
    if payload.rate_limit_per_minute is not None:
        key.rate_limit_per_minute = payload.rate_limit_per_minute
    if payload.usage_limit is not None:
        key.usage_limit = payload.usage_limit
    if payload.status is not None:
        key.status = payload.status
        key.suspended_at = (
            datetime.now(UTC) if payload.status == EntitlementStatus.SUSPENDED else None
        )
    await record_audit_event(
        db,
        action="api_key.update",
        resource_type="api_key",
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        resource_id=key.id,
    )
    await db.commit()
    await db.refresh(key)
    return ApiKeyResponse.model_validate(key)


@router.post("/{key_id}/regenerate", response_model=ApiKeyCreatedResponse)
async def regenerate_api_key(
    key_id: str,
    ctx: AuthContext = Depends(require_roles(UserRole.ADMIN, UserRole.CLIENT)),
    db: AsyncSession = Depends(get_db),
) -> ApiKeyCreatedResponse:
    key = await _get_org_api_key(db, key_id, ctx.organization.id)
    plaintext, prefix, key_hash = generate_api_key()
    key.key_prefix = prefix
    key.key_hash = key_hash
    key.status = EntitlementStatus.ACTIVE
    key.revoked_at = None
    key.suspended_at = None
    await record_audit_event(
        db,
        action="api_key.regenerate",
        resource_type="api_key",
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        resource_id=key.id,
    )
    await db.commit()
    await db.refresh(key)
    base = ApiKeyResponse.model_validate(key).model_dump()
    return ApiKeyCreatedResponse(**base, api_key=plaintext)


@router.get("/{key_id}/access-logs", response_model=list[ApiKeyAccessLogResponse])
async def get_api_key_access_logs(
    key_id: str,
    ctx: AuthContext = Depends(require_roles(UserRole.ADMIN, UserRole.CLIENT)),
    db: AsyncSession = Depends(get_db),
) -> list[ApiKeyAccessLogResponse]:
    rows = (
        (
            await db.execute(
                select(ApiKeyAccessLog)
                .where(
                    ApiKeyAccessLog.api_key_id == key_id,
                    ApiKeyAccessLog.organization_id == ctx.organization.id,
                )
                .order_by(ApiKeyAccessLog.created_at.desc())
                .limit(100)
            )
        )
        .scalars()
        .all()
    )
    return [ApiKeyAccessLogResponse.model_validate(r) for r in rows]


@router.delete("/{key_id}")
async def revoke_api_key(
    key_id: str,
    ctx: AuthContext = Depends(require_roles(UserRole.ADMIN, UserRole.CLIENT)),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    key = await _get_org_api_key(db, key_id, ctx.organization.id)
    key.status = EntitlementStatus.REVOKED
    key.revoked_at = datetime.now(UTC)
    await record_audit_event(
        db,
        action="api_key.revoke",
        resource_type="api_key",
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        resource_id=key.id,
    )
    await db.commit()
    return {"message": "API key revoked."}
