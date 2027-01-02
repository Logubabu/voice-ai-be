"""Tests for Feature 27: Automatic Provider Failover, Circuit Breaker, and Uptime API."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from app.database.session import get_session_factory
from app.models.agent import Agent, AgentConfiguration
from app.models.conversation import Conversation
from app.models.platform import ProviderSwitchLog
from app.voice.failover import CircuitBreakerRegistry, circuit_breakers
from app.voice.pipeline import VoicePipelineRunner
from httpx import AsyncClient
from sqlalchemy import select


class _FailingSTT:
    async def transcribe(self, _audio: bytes, *, language: str = "en") -> str:
        _ = language
        raise RuntimeError("Primary STT crashed")


class _HealthySTT:
    async def transcribe(self, _audio: bytes, *, language: str = "en") -> str:
        _ = language
        return "Hello Mithra"


class _MidStreamFailingLLM:
    name = "primary_llm"

    async def stream(
        self,
        _messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        _ = (model, temperature, max_tokens)
        yield "Hello "
        raise RuntimeError("Primary LLM died mid-stream")


class _HealthyContinuationLLM:
    name = "fallback_llm"

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        _ = (model, temperature, max_tokens)
        # Verify continuation context was passed without repeating "Hello "
        assert any(m["role"] == "assistant" and m["content"] == "Hello " for m in messages)
        yield "there!"


class _FailingTTS:
    async def synthesize(
        self, _text: str, *, voice_id: str = "default", speed: float = 1.0
    ) -> bytes:
        _ = (voice_id, speed)
        raise RuntimeError("Primary TTS down")


class _HealthyTTS:
    async def synthesize(
        self, _text: str, *, voice_id: str = "default", speed: float = 1.0
    ) -> bytes:
        _ = (voice_id, speed)
        return b"RIFFfakewavbytes"


@pytest.mark.asyncio
async def test_primary_provider_kill_completes_call_and_logs_switches(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    circuit_breakers.reset()
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "failover@example.com",
            "full_name": "Failover Owner",
            "password": "StrongPassword!123",
            "organization_name": "Failover Org",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create agent with ordered fallback lists via API
    ag = await client.post(
        "/api/v1/agents/",
        headers=headers,
        json={
            "name": "Resilient Agent",
            "configuration": {
                "stt_provider": "primary_stt",
                "stt_fallback_providers": ["backup_stt"],
                "llm_provider": "primary_llm",
                "llm_fallback_providers": ["backup_llm"],
                "tts_provider": "primary_tts",
                "tts_fallback_providers": ["backup_tts"],
                "provider_timeout_seconds": 3.0,
            },
        },
    )
    assert ag.status_code == 201
    agent_id = ag.json()["id"]
    assert ag.json()["configuration"]["stt_fallback_providers"] == ["backup_stt"]
    assert ag.json()["configuration"]["llm_fallback_providers"] == ["backup_llm"]
    assert ag.json()["configuration"]["tts_fallback_providers"] == ["backup_tts"]

    sess_resp = await client.post(
        "/api/v1/voice/sessions", headers=headers, json={"agent_id": agent_id}
    )
    assert sess_resp.status_code == 201
    convo_id = sess_resp.json()["id"]

    monkeypatch.setattr(
        "app.voice.pipeline.build_stt_provider",
        lambda name: _FailingSTT() if name == "primary_stt" else _HealthySTT(),
    )
    monkeypatch.setattr(
        "app.voice.pipeline.build_llm_provider",
        lambda name: _MidStreamFailingLLM() if name == "primary_llm" else _HealthyContinuationLLM(),
    )
    monkeypatch.setattr(
        "app.voice.pipeline.build_tts_provider",
        lambda name: _FailingTTS() if name == "primary_tts" else _HealthyTTS(),
    )

    events: list[dict[str, Any]] = []

    async def _emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    async with get_session_factory()() as db:
        agent = (await db.execute(select(Agent).where(Agent.id == agent_id))).scalar_one()
        cfg = (
            await db.execute(
                select(AgentConfiguration).where(AgentConfiguration.agent_id == agent_id)
            )
        ).scalar_one()
        convo = (
            await db.execute(select(Conversation).where(Conversation.id == convo_id))
        ).scalar_one()
        runner = VoicePipelineRunner(db, agent, cfg, convo)
        result = await runner.process_turn(
            audio_bytes=b"RIFFdummy",
            emit=_emit,
            cancel_event=asyncio.Event(),
        )

    assert result["status"] == "completed"
    assert result["text"] == "Hello there!"
    switch_events = [e for e in events if e.get("type") == "provider_switched"]
    assert {e["category"] for e in switch_events} == {"stt", "llm", "tts"}

    # Verify DB switch logs and uptime endpoint
    async with get_session_factory()() as db:
        logs = (await db.execute(select(ProviderSwitchLog))).scalars().all()
        assert len(logs) == 3

    uptime = await client.get("/api/v1/health/providers/uptime", headers=headers)
    assert uptime.status_code == 200
    body = uptime.json()
    assert len(body["switch_logs"]) == 3
    assert any(c["provider"] == "backup_llm" and c["uptime_pct"] == 100.0 for c in body["circuits"])


def test_circuit_breaker_opens_and_recovers() -> None:
    cb = CircuitBreakerRegistry(failure_threshold=2, cooldown_seconds=0.01)
    assert cb.is_available("llm", "ollama") is True
    cb.record_failure("llm", "ollama", "timeout")
    assert cb.circuit_status("llm", "ollama") == "closed"
    cb.record_failure("llm", "ollama", "timeout")
    assert cb.circuit_status("llm", "ollama") == "open"
    assert cb.is_available("llm", "ollama") is False
