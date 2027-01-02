"""Regression tests for Phase 1 security hardening."""

import pytest
from app.core.security_config import SecuritySettings
from app.database.session import get_session_factory
from app.models.platform import ApiKey
from httpx import AsyncClient
from sqlalchemy import func, select


async def _register(client: AsyncClient, email: str, org: str) -> dict:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "Test Owner",
            "password": "StrongPassword!123",
            "organization_name": org,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


@pytest.mark.asyncio
async def test_org_admin_cannot_modify_platform_subscriptions_or_escalate_role(
    client: AsyncClient,
) -> None:
    reg = await _register(client, "owner1@example.com", "Org One")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    # 1. Org admin cannot create plans or assign/extend/reactivate subscriptions
    r_plan = await client.post(
        "/api/v1/subscriptions/plans",
        headers=headers,
        json={"code": "free-hack", "name": "Free Hack"},
    )
    assert r_plan.status_code == 403

    r_assign = await client.post(
        "/api/v1/subscriptions/assign",
        headers=headers,
        json={"plan_code": "enterprise", "validity_days": 3650},
    )
    assert r_assign.status_code == 403

    r_extend = await client.post(
        "/api/v1/subscriptions/extend", headers=headers, json={"extra_days": 365}
    )
    assert r_extend.status_code == 403

    r_reactivate = await client.post("/api/v1/subscriptions/reactivate", headers=headers)
    assert r_reactivate.status_code == 403

    # 2. Org admin cannot create or invite a super_admin
    r_create_sa = await client.post(
        "/api/v1/users/",
        headers=headers,
        json={
            "email": "sa@example.com",
            "full_name": "Fake SA",
            "password": "StrongPassword!123",
            "role": "super_admin",
        },
    )
    assert r_create_sa.status_code == 403

    r_invite_sa = await client.post(
        "/api/v1/organizations/invites",
        headers=headers,
        json={"email": "invite-sa@example.com", "role": "super_admin"},
    )
    assert r_invite_sa.status_code == 403


@pytest.mark.asyncio
async def test_restricted_db_query_disabled_and_tools_require_admin(client: AsyncClient) -> None:
    reg = await _register(client, "owner2@example.com", "Org Two")
    admin_headers = {"Authorization": f"Bearer {reg['access_token']}"}

    # restricted_db_query is rejected
    r_sql = await client.post(
        "/api/v1/tools/",
        headers=admin_headers,
        json={"name": "DumpUsers", "tool_type": "restricted_db_query", "config": {}},
    )
    assert r_sql.status_code == 422

    # Create a standard user in the org and verify they cannot create tools
    r_u = await client.post(
        "/api/v1/users/",
        headers=admin_headers,
        json={
            "email": "member2@example.com",
            "full_name": "Standard User",
            "password": "StrongPassword!123",
            "role": "user",
        },
    )
    assert r_u.status_code == 201
    r_login = await client.post(
        "/api/v1/auth/login",
        json={"email": "member2@example.com", "password": "StrongPassword!123"},
    )
    user_headers = {"Authorization": f"Bearer {r_login.json()['access_token']}"}
    r_user_tool = await client.post(
        "/api/v1/tools/",
        headers=user_headers,
        json={"name": "UserTool", "tool_type": "web_search", "config": {}},
    )
    assert r_user_tool.status_code == 403


@pytest.mark.asyncio
async def test_api_key_scopes_and_webrtc_auth_and_turn_credentials(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg = await _register(client, "owner3@example.com", "Org Three")
    admin_headers = {"Authorization": f"Bearer {reg['access_token']}"}

    # Create an API key scoped ONLY to voice_bridge (no telecalling)
    r_key = await client.post(
        "/api/v1/api-keys/",
        headers=admin_headers,
        json={"name": "Limited Key", "scopes": ["voice_bridge"]},
    )
    assert r_key.status_code == 201, r_key.text
    raw_key = r_key.json()["api_key"]

    # Telecalling endpoint should reject key lacking telecalling scope
    r_tele = await client.get("/api/v1/telecalling/campaigns", headers={"X-API-Key": raw_key})
    assert r_tele.status_code == 403

    # WebRTC endpoints require authentication (clear cookies set by _register)
    client.cookies.clear()
    r_ice_unauth = await client.get("/api/v1/voice/webrtc/ice-servers")
    assert r_ice_unauth.status_code == 401
    r_patch_unauth = await client.patch(
        "/api/v1/voice/webrtc/patch", json={"pc_id": "x", "candidates": []}
    )
    assert r_patch_unauth.status_code == 401

    # Authenticated WebRTC ICE servers returns short-lived TURN credentials when configured
    monkeypatch.setenv("TURN_SHARED_SECRET", "super-turn-secret")
    monkeypatch.setenv("TURN_URLS", "turn:turn.example.com:3478")
    from app.core.config import get_settings

    get_settings.cache_clear()
    r_ice_auth = await client.get("/api/v1/voice/webrtc/ice-servers", headers=admin_headers)
    assert r_ice_auth.status_code == 200
    servers = r_ice_auth.json()["ice_servers"]
    assert any("username" in s and "credential" in s for s in servers)


@pytest.mark.asyncio
async def test_logout_revokes_refresh_and_voice_login_issues_jwt(client: AsyncClient) -> None:
    reg = await _register(client, "owner4@example.com", "Org Four")
    refresh_token = reg["refresh_token"]

    # voice-login issues short-lived JWT without persisting an ApiKey row
    r_vl = await client.post(
        "/api/v1/auth/voice-login",
        json={"email": "owner4@example.com", "password": "StrongPassword!123"},
    )
    assert r_vl.status_code == 200
    vl_data = r_vl.json()
    assert vl_data["token_type"] == "bearer"
    assert vl_data["access_token"].count(".") == 2

    async with get_session_factory()() as db:
        key_count = (await db.execute(select(func.count(ApiKey.id)))).scalar_one()
        assert key_count == 0

    # Logout revokes refresh session
    r_logout = await client.post("/api/v1/auth/logout", json={"refresh_token": refresh_token})
    assert r_logout.status_code == 200

    r_refresh = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
    assert r_refresh.status_code == 401


def test_production_startup_fails_without_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.delenv("ENCRYPTION_KEY", raising=False)
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        SecuritySettings(_env_file=None)
