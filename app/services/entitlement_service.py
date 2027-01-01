"""Backend feature-permission, API-key scope, and entitlement enforcement."""

from datetime import UTC, datetime

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext, get_auth_context
from app.core.constants import EntitlementStatus, UserRole
from app.core.errors import ForbiddenError
from app.database.session import get_db
from app.models.entitlements import ApiKeyAccessLog, EntitlementAssignment, FeaturePermission
from app.models.platform import ApiKey
from app.services.usage_service import UsageMeteringService


class EntitlementService:
    """Validates feature permissions, key scopes, expirations, and category quotas."""

    @staticmethod
    async def log_key_access(
        db: AsyncSession,
        *,
        organization_id: str,
        api_key_id: str,
        feature_code: str,
        endpoint: str,
        status_code: int,
        allowed: bool,
        reason: str | None = None,
        ip_address: str | None = None,
    ) -> None:
        db.add(
            ApiKeyAccessLog(
                organization_id=organization_id,
                api_key_id=api_key_id,
                feature_code=feature_code,
                endpoint=endpoint,
                status_code=status_code,
                allowed=allowed,
                reason=reason,
                ip_address=ip_address,
            )
        )
        await db.flush()

    @staticmethod
    async def check_feature_access(
        db: AsyncSession,
        ctx: AuthContext,
        feature_code: str,
        category: str | None = None,
        endpoint: str = "",
        ip_address: str | None = None,
    ) -> None:
        """Enforce backend feature permissions, entitlement expiry, and category quotas."""
        # 1. API Key scope & status check
        if ctx.auth_method == "api_key" and ctx.api_key_id:
            key = (
                await db.execute(select(ApiKey).where(ApiKey.id == ctx.api_key_id))
            ).scalar_one_or_none()
            if key is None or key.revoked_at is not None or key.status != EntitlementStatus.ACTIVE:
                raise ForbiddenError("API key is inactive, suspended, or revoked.")
            if key.usage_limit is not None and key.usage_count > key.usage_limit:
                await EntitlementService.log_key_access(
                    db,
                    organization_id=ctx.organization.id,
                    api_key_id=key.id,
                    feature_code=feature_code,
                    endpoint=endpoint,
                    status_code=403,
                    allowed=False,
                    reason="API key usage limit exceeded",
                    ip_address=ip_address,
                )
                await db.commit()
                raise ForbiddenError("API key usage limit exceeded.")
            if key.scopes and "*" not in key.scopes and feature_code not in key.scopes:
                await EntitlementService.log_key_access(
                    db,
                    organization_id=ctx.organization.id,
                    api_key_id=key.id,
                    feature_code=feature_code,
                    endpoint=endpoint,
                    status_code=403,
                    allowed=False,
                    reason=f"Feature '{feature_code}' not permitted for this API key",
                    ip_address=ip_address,
                )
                await db.commit()
                raise ForbiddenError(f"API key does not permit feature '{feature_code}'.")

        # 2. User-level feature permission check (unless Super Admin)
        target_user_id = ctx.user_id
        if target_user_id and ctx.role != UserRole.SUPER_ADMIN:
            perm = (
                await db.execute(
                    select(FeaturePermission).where(
                        FeaturePermission.organization_id == ctx.organization.id,
                        FeaturePermission.user_id == target_user_id,
                        FeaturePermission.feature_code == feature_code,
                    )
                )
            ).scalar_one_or_none()
            if perm is not None and not perm.is_enabled:
                raise ForbiddenError(f"Feature '{feature_code}' is disabled for your account.")

        # 3. Granular EntitlementAssignment expiry/allowance check
        if target_user_id:
            ent = (
                await db.execute(
                    select(EntitlementAssignment).where(
                        EntitlementAssignment.organization_id == ctx.organization.id,
                        EntitlementAssignment.user_id == target_user_id,
                        EntitlementAssignment.feature_code == feature_code,
                    )
                )
            ).scalar_one_or_none()
            if ent is not None:
                if ent.status in {
                    EntitlementStatus.EXPIRED,
                    EntitlementStatus.SUSPENDED,
                    EntitlementStatus.REVOKED,
                    EntitlementStatus.EXHAUSTED,
                }:
                    raise ForbiddenError(f"Entitlement for '{feature_code}' is {ent.status}.")
                now = datetime.now(UTC)
                if ent.expires_at and ent.expires_at.replace(tzinfo=UTC) < now:
                    ent.status = EntitlementStatus.EXPIRED
                    await db.commit()
                    raise ForbiddenError(f"Entitlement for '{feature_code}' has expired.")
                if ent.usage_allowance is not None and ent.usage_consumed >= ent.usage_allowance:
                    ent.status = EntitlementStatus.EXHAUSTED
                    await db.commit()
                    raise ForbiddenError(f"Usage allowance exhausted for '{feature_code}'.")

        # 4. Subscription category quota check
        if category:
            allowed, _remaining, reason = await UsageMeteringService.check_category_quota(
                db, ctx.organization.id, category
            )
            if not allowed:
                raise ForbiddenError(reason or f"Quota exceeded for category '{category}'.")

        if ctx.auth_method == "api_key" and ctx.api_key_id:
            await EntitlementService.log_key_access(
                db,
                organization_id=ctx.organization.id,
                api_key_id=ctx.api_key_id,
                feature_code=feature_code,
                endpoint=endpoint,
                status_code=200,
                allowed=True,
                ip_address=ip_address,
            )


def require_feature(feature_code: str, category: str | None = None):
    """FastAPI dependency enforcing backend feature permission & category quota."""

    async def _guard(
        request: Request,
        ctx: AuthContext = Depends(get_auth_context),
        db: AsyncSession = Depends(get_db),
    ) -> AuthContext:
        ip = request.client.host if request.client else None
        await EntitlementService.check_feature_access(
            db,
            ctx,
            feature_code=feature_code,
            category=category,
            endpoint=str(request.url.path),
            ip_address=ip,
        )
        return ctx

    return _guard
