"""FastAPI authentication, tenant isolation, and RBAC dependencies."""

from dataclasses import dataclass, field
from datetime import UTC, datetime

from fastapi import Depends, Header, Query, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ACCESS_COOKIE_NAME,
    API_KEY_DISPLAY_LEN,
    ROLE_HIERARCHY,
    UserRole,
)
from app.core.errors import ForbiddenError, UnauthorizedError
from app.core.security import decode_token, verify_hash_constant_time
from app.database.session import get_db, set_tenant_rls_context
from app.models.identity import Organization, User
from app.models.platform import ApiKey


@dataclass(slots=True)
class AuthContext:
    """Resolved authenticated caller bound to a single tenant organization."""

    user: User | None
    organization: Organization
    role: str
    auth_method: str  # "jwt" | "api_key"
    api_key_id: str | None = None
    api_key_scopes: list[str] = field(default_factory=list)

    @property
    def user_id(self) -> str | None:
        return self.user.id if self.user else None


def _extract_bearer(authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return None


def enforce_role_hierarchy(actor_role: str, target_role: str) -> None:
    """Ensure caller cannot create, invite, or promote a user above/equal to their own privilege."""
    if actor_role == UserRole.SUPER_ADMIN:
        return
    if target_role == UserRole.SUPER_ADMIN:
        raise ForbiddenError("Only a super_admin can assign or manage super_admin.")
    actor_rank = ROLE_HIERARCHY.get(actor_role, 0)
    target_rank = ROLE_HIERARCHY.get(target_role, 0)
    if target_rank > actor_rank:
        raise ForbiddenError("Cannot assign a role higher than your own.")


async def authenticate_api_key(db: AsyncSession, raw_key: str) -> AuthContext:
    """Validate an API key with status, expiry, usage limit, org, and assigned user checks."""
    prefix = raw_key[:API_KEY_DISPLAY_LEN]
    candidates = (
        (
            await db.execute(
                select(ApiKey).where(ApiKey.key_prefix == prefix, ApiKey.revoked_at.is_(None))
            )
        )
        .scalars()
        .all()
    )
    for key in candidates:
        if verify_hash_constant_time(raw_key, key.key_hash):
            if key.status != "active" or key.suspended_at is not None:
                raise UnauthorizedError(f"API key is {key.status}.")
            if key.expires_at and key.expires_at.replace(tzinfo=UTC) < datetime.now(UTC):
                key.status = "expired"
                await db.commit()
                raise UnauthorizedError("API key has expired.")
            if key.usage_limit is not None and key.usage_count >= key.usage_limit:
                key.status = "exhausted"
                await db.commit()
                raise UnauthorizedError("API key usage limit exhausted.")
            org = (
                await db.execute(select(Organization).where(Organization.id == key.organization_id))
            ).scalar_one_or_none()
            if org is None or not org.is_active:
                raise UnauthorizedError("Organization is inactive.")
            assigned_user: User | None = None
            if key.assigned_user_id:
                assigned_user = (
                    await db.execute(select(User).where(User.id == key.assigned_user_id))
                ).scalar_one_or_none()
                if assigned_user is None or not assigned_user.is_active:
                    raise UnauthorizedError("Assigned user account is inactive.")
            key.usage_count += 1
            key.last_used_at = datetime.now(UTC)
            await db.commit()
            await set_tenant_rls_context(db, org.id)
            return AuthContext(
                user=assigned_user,
                organization=org,
                role=assigned_user.role if assigned_user else UserRole.CLIENT,
                auth_method="api_key",
                api_key_id=key.id,
                api_key_scopes=list(key.scopes or []),
            )
    raise UnauthorizedError("Invalid API key.")


async def get_auth_context(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    token_query: str | None = Query(default=None, alias="token"),
    db: AsyncSession = Depends(get_db),
) -> AuthContext:
    """Authenticate caller via JWT Bearer, HTTP-only cookie, or prefix-indexed API key."""
    if x_api_key:
        return await authenticate_api_key(db, x_api_key)

    raw_token = (
        _extract_bearer(authorization) or request.cookies.get(ACCESS_COOKIE_NAME) or token_query
    )
    if not raw_token:
        raise UnauthorizedError("Authentication credentials required.")
    try:
        payload = decode_token(raw_token, expected_type="access")
    except Exception as exc:
        raise UnauthorizedError("Invalid or expired access token.") from exc

    user_id = str(payload.get("sub", ""))
    org_id = str(payload.get("org_id", ""))
    role = str(payload.get("role", UserRole.USER))
    token_scopes = list(payload.get("scopes") or [])

    user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if user is None or not user.is_active:
        raise UnauthorizedError("User account is inactive or missing.")
    org = (
        await db.execute(select(Organization).where(Organization.id == org_id))
    ).scalar_one_or_none()
    if org is None or not org.is_active:
        raise UnauthorizedError("Organization is inactive or missing.")

    await set_tenant_rls_context(db, org.id)
    return AuthContext(
        user=user,
        organization=org,
        role=role,
        auth_method="jwt",
        api_key_scopes=token_scopes,
    )


def require_roles(*allowed_roles: str):
    """Return a dependency restricting access to explicit RBAC roles."""

    async def _guard(ctx: AuthContext = Depends(get_auth_context)) -> AuthContext:
        if ctx.role not in allowed_roles and ctx.role != UserRole.SUPER_ADMIN:
            raise ForbiddenError("Insufficient role permissions.")
        return ctx

    return _guard


def require_scopes(*required_scopes: str):
    """Enforce API-key / session token scopes when present on the caller context."""

    async def _guard(ctx: AuthContext = Depends(get_auth_context)) -> AuthContext:
        if ctx.auth_method == "api_key" or ctx.api_key_scopes:
            granted = set(ctx.api_key_scopes)
            if not any(scope in granted for scope in required_scopes):
                raise ForbiddenError(
                    f"API key lacks required scope(s): {', '.join(required_scopes)}."
                )
        return ctx

    return _guard
