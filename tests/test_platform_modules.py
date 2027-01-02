"""Tests for API keys, entitlements, usage metering, Telecalling, Voice Bridge, and Uptime."""

from datetime import UTC, datetime, timedelta

import pytest
from app.core.constants import UsageCategory
from app.database.session import get_session_factory
from app.services.usage_service import UsageMeteringService
from httpx import AsyncClient


async def _register_admin(client: AsyncClient, email: str, org_name: str) -> dict[str, str]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "Platform Admin",
            "password": "StrongPassword!123",
            "organization_name": org_name,
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    return {
        "token": data["access_token"],
        "user_id": data["user"]["id"],
        "org_id": data["organization"]["id"],
    }


@pytest.mark.asyncio
async def test_api_key_lifecycle_permissions_and_revocation(client: AsyncClient) -> None:
    admin = await _register_admin(client, "keys-admin@example.com", "Keys Org")
    headers = {"Authorization": f"Bearer {admin['token']}"}

    # Create API key scoped only to telecalling.incoming
    create_resp = await client.post(
        "/api/v1/api-keys/",
        headers=headers,
        json={
            "name": "Voice Edge Key",
            "scopes": ["telecalling", "telecalling.incoming"],
            "rate_limit_per_minute": 60,
            "usage_limit": 100,
            "expires_in_days": 30,
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    key_data = create_resp.json()
    raw_key = key_data["api_key"]
    key_id = key_data["id"]

    # Valid scope succeeds
    ok_resp = await client.post(
        "/api/v1/telecalling/incoming",
        headers={"X-API-Key": raw_key},
        json={"caller_number": "+15550101", "callee_number": "+15550102", "consent_verified": True},
    )
    assert ok_resp.status_code == 201, ok_resp.text

    # Unassigned scope (telecalling.outgoing) is blocked on backend
    denied_resp = await client.post(
        "/api/v1/telecalling/outgoing",
        headers={"X-API-Key": raw_key},
        json={"callee_number": "+15550199", "consent_verified": True},
    )
    assert denied_resp.status_code == 403

    # Suspend key -> immediately rejected
    susp = await client.patch(
        f"/api/v1/api-keys/{key_id}",
        headers=headers,
        json={"status": "suspended"},
    )
    assert susp.status_code == 200
    after_susp = await client.get("/api/v1/telecalling/calls", headers={"X-API-Key": raw_key})
    assert after_susp.status_code == 401

    # Revoke key -> rejected
    rev = await client.delete(f"/api/v1/api-keys/{key_id}", headers=headers)
    assert rev.status_code == 200
    after_rev = await client.get("/api/v1/telecalling/calls", headers={"X-API-Key": raw_key})
    assert after_rev.status_code == 401

    # Missing or invalid API key -> rejected (clear session cookie from registration)
    client.cookies.clear()
    assert (await client.get("/api/v1/telecalling/calls")).status_code == 401
    assert (
        await client.get("/api/v1/telecalling/calls", headers={"X-API-Key": "mth_invalid_key"})
    ).status_code == 401


@pytest.mark.asyncio
async def test_user_feature_permission_matrix_and_subscription_quota(client: AsyncClient) -> None:
    admin = await _register_admin(client, "ent-admin@example.com", "Entitlement Org")
    headers = {"Authorization": f"Bearer {admin['token']}"}

    # Disable telecalling.outgoing for this user in DB
    perm_resp = await client.put(
        f"/api/v1/entitlements/users/{admin['user_id']}/permissions",
        headers=headers,
        json={"permissions": [{"feature_code": "telecalling.outgoing", "is_enabled": False}]},
    )
    assert perm_resp.status_code == 200

    blocked = await client.post(
        "/api/v1/telecalling/outgoing",
        headers=headers,
        json={"callee_number": "+15550200", "consent_verified": True},
    )
    assert blocked.status_code == 403

    # Manual subscription assignment requires platform super_admin
    from app.core.security import create_access_token

    sa_token = create_access_token(admin["user_id"], admin["org_id"], "super_admin")
    sa_headers = {"Authorization": f"Bearer {sa_token}"}
    sub_resp = await client.post(
        "/api/v1/subscriptions/assign",
        headers=sa_headers,
        json={
            "plan_code": "custom-voice",
            "plan_type": "custom",
            "included_categories": ["telecalling", "voice_to_text"],
            "category_quotas": {"telecalling": 10},
            "validity_days": 30,
        },
    )
    assert sub_resp.status_code == 200
    assert sub_resp.json()["status"] == "active"

    # Suspend subscription -> telecalling blocked
    await client.post("/api/v1/subscriptions/suspend", headers=sa_headers)
    sub_blocked = await client.post(
        "/api/v1/telecalling/incoming",
        headers=headers,
        json={"caller_number": "+15550101", "consent_verified": True},
    )
    assert sub_blocked.status_code == 403


@pytest.mark.asyncio
async def test_four_category_usage_metering_and_idempotency(
    client: AsyncClient,
) -> None:
    admin = await _register_admin(client, "usage-admin@example.com", "Usage Org")
    headers = {"Authorization": f"Bearer {admin['token']}"}

    # Record separate Embedding vs LLM events + idempotency deduplication
    async with get_session_factory()() as db_session:
        ev1 = await UsageMeteringService.record_event(
            db_session,
            organization_id=admin["org_id"],
            category=UsageCategory.EMBEDDING,
            operation="kb.embed",
            quantity=120,
            unit="tokens",
            input_tokens=120,
            idempotency_key="idem-emb-1",
        )
        ev_dup = await UsageMeteringService.record_event(
            db_session,
            organization_id=admin["org_id"],
            category=UsageCategory.EMBEDDING,
            operation="kb.embed",
            quantity=120,
            unit="tokens",
            input_tokens=120,
            idempotency_key="idem-emb-1",
        )
        ev_llm = await UsageMeteringService.record_event(
            db_session,
            organization_id=admin["org_id"],
            category=UsageCategory.LLM,
            operation="chat.completion",
            quantity=350,
            unit="tokens",
            input_tokens=200,
            output_tokens=150,
            idempotency_key="idem-llm-1",
        )
        await db_session.commit()
    assert ev1 is not None
    assert ev_dup is None
    assert ev_llm is not None

    dash = await client.get("/api/v1/usage/dashboard", headers=headers)
    assert dash.status_code == 200
    cats = {c["category"]: c for c in dash.json()["categories"]}
    assert cats["embedding"]["total_quantity"] == 120.0
    assert cats["llm"]["total_quantity"] == 350.0


@pytest.mark.asyncio
async def test_telecalling_voice_bridge_crm_and_uptime_ssrf(client: AsyncClient) -> None:
    admin = await _register_admin(client, "ops-admin@example.com", "Ops Org")
    headers = {"Authorization": f"Bearer {admin['token']}"}

    # Telecalling opt-out enforcement & completion metering
    contact = (
        await client.post(
            "/api/v1/telecalling/contacts",
            headers=headers,
            json={"phone_number": "+15550999", "full_name": "Opt Out User"},
        )
    ).json()
    await client.post(f"/api/v1/telecalling/contacts/{contact['id']}/opt-out", headers=headers)
    opt_out_call = await client.post(
        "/api/v1/telecalling/outgoing",
        headers=headers,
        json={"contact_id": contact["id"], "callee_number": "+15550999", "consent_verified": True},
    )
    assert opt_out_call.status_code == 403

    in_call = (
        await client.post(
            "/api/v1/telecalling/incoming",
            headers=headers,
            json={"caller_number": "+15550111", "consent_verified": True},
        )
    ).json()
    comp = await client.post(
        f"/api/v1/telecalling/calls/{in_call['id']}/complete",
        headers=headers,
        json={"duration_seconds": 65, "summary_text": "Customer interested in demo"},
    )
    assert comp.status_code == 200
    assert comp.json()["billable_minutes"] == 1.1

    # Voice Bridge capabilities & unsupported language rejection
    caps = (await client.get("/api/v1/voice-bridge/capabilities", headers=headers)).json()
    assert "en" in caps["supported_languages"]
    bad_lang = await client.post(
        "/api/v1/voice-bridge/profiles",
        headers=headers,
        json={"name": "Global Desk", "supported_languages": ["xx-unknown"]},
    )
    assert bad_lang.status_code == 422

    # CRM & Appointment booking
    crm_c = await client.post(
        "/api/v1/crm/contacts",
        headers=headers,
        json={"full_name": "Jane Lead", "phone": "+15550777", "crm_provider": "twenty_crm"},
    )
    assert crm_c.status_code == 201
    start = datetime.now(UTC) + timedelta(days=1)
    appt = await client.post(
        "/api/v1/appointments/",
        headers=headers,
        json={
            "title": "Product Demo",
            "start_time": start.isoformat(),
            "end_time": (start + timedelta(minutes=30)).isoformat(),
            "timezone": "UTC",
        },
    )
    assert appt.status_code == 201

    # Uptime SSRF protection
    for blocked_url in [
        "http://localhost:8000/health",
        "http://127.0.0.1:5432",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
    ]:
        ssrf = await client.post(
            "/api/v1/uptime/services",
            headers=headers,
            json={"name": "Bad Target", "service_type": "api", "target_url": blocked_url},
        )
        assert ssrf.status_code == 422, f"SSRF failed to block {blocked_url}"

    # Provider health includes Tiny ASR, Omni Voice, Sherpa-ONNX, Vosk, Moonshine, Qwen3-ASR
    health = (await client.get("/api/v1/health/providers")).json()
    names = {p["name"] for p in health["providers"]}
    for expected in [
        "tiny_asr",
        "omni_voice",
        "sherpa_onnx",
        "vosk",
        "moonshine",
        "qwen3_asr",
        "qwen3_tts",
        "chatterbox",
        "kokoro_82m",
        "cosyvoice_3",
        "pocket_tts",
        "fs_tts",
        "cerebras",
        "huggingface",
        "openrouter",
        "rnnoise",
    ]:
        assert expected in names

    # Voice FE credential login -> short-lived Bearer session token
    client.cookies.clear()
    vlogin = await client.post(
        "/api/v1/auth/voice-login",
        json={"email": "ops-admin@example.com", "password": "StrongPassword!123"},
    )
    assert vlogin.status_code == 200, vlogin.text
    vtoken = vlogin.json()["access_token"]
    assert vtoken.count(".") == 2
    agents_resp = await client.get("/api/v1/agents/", headers={"Authorization": f"Bearer {vtoken}"})
    assert agents_resp.status_code == 200
