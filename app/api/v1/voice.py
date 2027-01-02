"""Real-time Voice AI session lifecycle, WebSocket streaming, barge-in, and WebRTC signaling."""

import base64
import hashlib
import hmac
import logging
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import (
    AuthContext,
    authenticate_api_key,
    get_auth_context,
    require_scopes,
)
from app.core.config import get_settings
from app.core.constants import (
    ACCESS_COOKIE_NAME,
    ConversationStatus,
    FeatureCode,
)
from app.core.errors import NotFoundError
from app.core.security import decode_token
from app.database.session import get_db, get_session_factory
from app.models.agent import Agent, AgentConfiguration
from app.models.conversation import Conversation, ConversationMessage
from app.models.identity import Organization, User
from app.schemas.platform import ConversationCreateRequest, ConversationResponse
from app.voice.pipeline import VoicePipelineRunner, voice_sessions
from app.voice.webrtc_pipeline import webrtc_manager

router = APIRouter(prefix="/voice", tags=["voice"])
logger = logging.getLogger(__name__)


@router.post("/sessions", response_model=ConversationResponse, status_code=201)
async def create_voice_session(
    payload: ConversationCreateRequest,
    ctx: AuthContext = Depends(
        require_scopes(
            FeatureCode.VOICE_TO_TEXT,
            FeatureCode.LLM_TEXT,
            FeatureCode.LLM_RESPONSE,
            FeatureCode.TEXT_TO_VOICE,
        )
    ),
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    """Create a real conversation session bound to a tenant-scoped agent."""
    agent = (
        await db.execute(
            select(Agent)
            .options(selectinload(Agent.configuration))
            .where(Agent.id == payload.agent_id, Agent.organization_id == ctx.organization.id)
        )
    ).scalar_one_or_none()
    if agent is None:
        raise NotFoundError("Agent")

    cfg = agent.configuration
    convo = Conversation(
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        agent_id=agent.id,
        status=ConversationStatus.ACTIVE,
        channel=payload.channel,
        recording_consent=payload.recording_consent,
        llm_provider=cfg.llm_provider if cfg else None,
        stt_provider=cfg.stt_provider if cfg else None,
        tts_provider=cfg.tts_provider if cfg else None,
    )
    db.add(convo)
    await db.flush()
    if cfg and cfg.welcome_message:
        db.add(
            ConversationMessage(
                conversation_id=convo.id,
                role="assistant",
                content=cfg.welcome_message,
            )
        )
    await db.commit()
    return ConversationResponse.model_validate(convo)


@router.post("/sessions/{session_id}/end", response_model=ConversationResponse)
async def end_voice_session(
    session_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    """Terminate a voice session cleanly and persist real elapsed duration."""
    convo = (
        await db.execute(
            select(Conversation).where(
                Conversation.id == session_id,
                Conversation.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if convo is None:
        raise NotFoundError("Conversation session")

    voice_sessions.interrupt(session_id)
    voice_sessions.remove(session_id)
    now = datetime.now(UTC)
    started = (
        convo.started_at.replace(tzinfo=UTC)
        if convo.started_at.tzinfo is None
        else convo.started_at
    )
    convo.ended_at = now
    convo.duration_seconds = round(max(0.0, (now - started).total_seconds()), 2)
    if convo.status == ConversationStatus.ACTIVE:
        convo.status = ConversationStatus.COMPLETED
    await db.commit()
    await webrtc_manager.stop_session(session_id)
    return ConversationResponse.model_validate(convo)


@router.post("/sessions/{session_id}/interrupt")
async def interrupt_voice_session(
    session_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> dict[str, object]:
    """Signal immediate barge-in interruption for an active session."""
    convo = (
        await db.execute(
            select(Conversation.id).where(
                Conversation.id == session_id,
                Conversation.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if convo is None:
        raise NotFoundError("Conversation session")
    return {"interrupted": voice_sessions.interrupt(session_id)}


class WebRTCCandidateItem(BaseModel):
    candidate: str | None = None
    sdp_mid: str | None = None
    sdp_mline_index: int | None = None


class WebRTCOfferRequest(BaseModel):
    sdp: str
    type: str = "offer"
    pc_id: str | None = None
    session_id: str
    language: str | None = None
    voice_id: str | None = None


class WebRTCPatchRequest(BaseModel):
    pc_id: str
    candidates: list[WebRTCCandidateItem]


@router.get("/webrtc/ice-servers")
async def get_webrtc_ice_servers(
    ctx: AuthContext = Depends(get_auth_context),
) -> dict[str, object]:
    """Return authenticated ICE servers (STUN + short-lived HMAC TURN credentials)."""
    servers: list[dict[str, object]] = list(webrtc_manager.get_ice_servers_payload())
    sec = get_settings().security
    if sec.turn_shared_secret and sec.turn_urls:
        expiry = int(datetime.now(UTC).timestamp()) + sec.turn_ttl_seconds
        username = f"{expiry}:{ctx.organization.id}"
        digest = hmac.new(
            sec.turn_shared_secret.encode("utf-8"),
            username.encode("utf-8"),
            hashlib.sha1,
        ).digest()
        credential = base64.b64encode(digest).decode("ascii")
        urls = [u.strip() for u in sec.turn_urls.split(",") if u.strip()]
        if urls:
            servers.append(
                {
                    "urls": urls,
                    "username": username,
                    "credential": credential,
                    "ttl_seconds": sec.turn_ttl_seconds,
                }
            )
    return {"ice_servers": servers}


@router.post("/webrtc/offer")
async def webrtc_offer(
    req: WebRTCOfferRequest,
    ctx: AuthContext = Depends(
        require_scopes(
            FeatureCode.VOICE_TO_TEXT,
            FeatureCode.LLM_TEXT,
            FeatureCode.LLM_RESPONSE,
            FeatureCode.TEXT_TO_VOICE,
        )
    ),
) -> dict[str, object]:
    """Negotiate WebRTC SDP offer/answer and attach Pipecat real-time pipeline."""
    async with get_session_factory()() as db:
        convo = (
            await db.execute(
                select(Conversation).where(
                    Conversation.id == req.session_id,
                    Conversation.organization_id == ctx.organization.id,
                )
            )
        ).scalar_one_or_none()
        if convo is None or not convo.agent_id:
            raise NotFoundError("Conversation session")

        agent = (
            await db.execute(
                select(Agent)
                .options(selectinload(Agent.configuration))
                .where(Agent.id == convo.agent_id, Agent.organization_id == ctx.organization.id)
            )
        ).scalar_one_or_none()
        if agent is None:
            raise NotFoundError("Agent")

        agent_cfg = agent.configuration or AgentConfiguration(agent_id=agent.id)
        if req.language:
            agent.language = req.language
        if req.voice_id and req.voice_id != "default":
            agent_cfg.voice_id = req.voice_id

        runner = VoicePipelineRunner(None, agent, agent_cfg, convo)

    return await webrtc_manager.handle_offer(
        sdp=req.sdp,
        sdp_type=req.type,
        pc_id=req.pc_id,
        session_id=req.session_id,
        runner=runner,
        db_session=None,
    )


@router.patch("/webrtc/patch")
async def webrtc_patch(
    req: WebRTCPatchRequest,
    _ctx: AuthContext = Depends(get_auth_context),
) -> dict[str, str]:
    """Handle trickle ICE candidates from an authenticated browser peer."""
    await webrtc_manager.handle_patch(
        pc_id=req.pc_id,
        candidates=[c.model_dump() for c in req.candidates],
    )
    return {"status": "ok"}


async def _authenticate_ws_jwt(db: AsyncSession, token: str) -> str | None:
    try:
        payload = decode_token(token, expected_type="access")
    except Exception:
        return None
    user_id = str(payload.get("sub", ""))
    org_id = str(payload.get("org_id", ""))
    if not user_id or not org_id:
        return None
    user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if user is None or not user.is_active:
        return None
    org = (
        await db.execute(select(Organization).where(Organization.id == org_id))
    ).scalar_one_or_none()
    if org is None or not org.is_active:
        return None
    return org.id


@router.websocket("/ws/{session_id}")
async def voice_websocket(websocket: WebSocket, session_id: str) -> None:
    """Authenticated bidirectional WebSocket endpoint for real-time text/audio turns & barge-in."""
    await websocket.accept()
    org_id = ""
    token = websocket.query_params.get("token") or websocket.cookies.get(ACCESS_COOKIE_NAME)
    header_api_key = websocket.headers.get("x-api-key")

    async with get_session_factory()() as auth_db:
        if token:
            org_id = (await _authenticate_ws_jwt(auth_db, token)) or ""
            if not org_id:
                await websocket.close(code=4401, reason="Invalid or inactive token account.")
                return
        elif header_api_key:
            try:
                ctx = await authenticate_api_key(auth_db, header_api_key)
                org_id = ctx.organization.id
            except Exception as exc:
                await websocket.close(code=4401, reason=str(exc)[:100])
                return
        else:
            # Browser WebSocket clients send token or API key in initial frame
            try:
                first_msg = await websocket.receive_json()
            except Exception:
                await websocket.close(code=4401, reason="Authentication required.")
                return
            raw_token = str(first_msg.get("token") or first_msg.get("access_token") or "").strip()
            raw_key = str(first_msg.get("api_key", "")).strip()
            if raw_token:
                org_id = (await _authenticate_ws_jwt(auth_db, raw_token)) or ""
            elif raw_key and raw_key.count(".") == 2:
                # Short-lived JWT session token passed in api_key field
                org_id = (await _authenticate_ws_jwt(auth_db, raw_key)) or ""
            elif raw_key:
                try:
                    ctx = await authenticate_api_key(auth_db, raw_key)
                    org_id = ctx.organization.id
                except Exception as exc:
                    await websocket.close(code=4401, reason=str(exc)[:100])
                    return
            if not org_id:
                await websocket.close(code=4401, reason="Invalid or expired credentials.")
                return

    cancel_event = voice_sessions.register(session_id)

    async with get_session_factory()() as db:
        convo = (
            await db.execute(
                select(Conversation).where(
                    Conversation.id == session_id, Conversation.organization_id == org_id
                )
            )
        ).scalar_one_or_none()
        if convo is None or not convo.agent_id:
            await websocket.send_json({"type": "error", "message": "Session not found."})
            await websocket.close(code=4404)
            voice_sessions.remove(session_id)
            return

        agent = (
            await db.execute(
                select(Agent)
                .options(selectinload(Agent.configuration))
                .where(Agent.id == convo.agent_id, Agent.organization_id == org_id)
            )
        ).scalar_one_or_none()
        if agent is None:
            await websocket.send_json({"type": "error", "message": "Agent not found."})
            await websocket.close(code=4404)
            voice_sessions.remove(session_id)
            return

        config = agent.configuration or AgentConfiguration(agent_id=agent.id)
        runner = VoicePipelineRunner(db, agent, config, convo)
        await websocket.send_json(
            {
                "type": "connected",
                "session_id": session_id,
                "agent_name": agent.name,
                "welcome_message": config.welcome_message,
                "providers": {
                    "llm": config.llm_provider,
                    "stt": config.stt_provider,
                    "tts": config.tts_provider,
                },
            }
        )
        if config.welcome_message:
            from app.providers.tts.providers import build_tts_provider

            for tts_name in (config.tts_provider, "piper"):
                try:
                    tts_svc = build_tts_provider(tts_name)
                    audio_bytes = await tts_svc.synthesize(
                        config.welcome_message,
                        voice_id=config.voice_id,
                        speed=config.speech_speed,
                    )
                    await websocket.send_json(
                        {
                            "type": "audio",
                            "format": "wav",
                            "data_base64": base64.b64encode(audio_bytes).decode("ascii"),
                        }
                    )
                    break
                except Exception as exc:
                    logger.debug("Welcome TTS failed with %s: %s", tts_name, exc)

        async def emit(event: dict[str, object]) -> None:
            await websocket.send_json(event)

        try:
            while True:
                data = await websocket.receive_json()
                msg_type = str(data.get("type", ""))
                if msg_type in {"interrupt", "barge_in"}:
                    voice_sessions.interrupt(session_id)
                    await emit({"type": "interrupted", "message": "Active response interrupted."})
                elif msg_type in {"session.auth", "session.config"}:
                    continue
                elif msg_type == "ping":
                    await emit({"type": "pong"})
                elif msg_type == "user_text":
                    cancel_event = voice_sessions.reset_interrupt(session_id)
                    await runner.process_turn(
                        user_text=str(data.get("text", "")),
                        emit=emit,
                        cancel_event=cancel_event,
                    )
                elif msg_type == "user_audio":
                    raw_b64 = str(data.get("data_base64", ""))
                    if raw_b64:
                        cancel_event = voice_sessions.reset_interrupt(session_id)
                        await runner.process_turn(
                            audio_bytes=base64.b64decode(raw_b64),
                            emit=emit,
                            cancel_event=cancel_event,
                        )
                elif msg_type == "end":
                    break
        except WebSocketDisconnect:
            pass
        finally:
            voice_sessions.interrupt(session_id)
            voice_sessions.remove(session_id)
            now = datetime.now(UTC)
            started = (
                convo.started_at.replace(tzinfo=UTC)
                if convo.started_at.tzinfo is None
                else convo.started_at
            )
            convo.ended_at = now
            convo.duration_seconds = round(max(0.0, (now - started).total_seconds()), 2)
            if convo.status == ConversationStatus.ACTIVE:
                convo.status = ConversationStatus.COMPLETED
            await db.commit()
