"""Voice Bridge: Multilingual AI Communication & Business Routing endpoints."""

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext, require_scopes
from app.core.config import get_settings
from app.core.constants import FeatureCode
from app.core.errors import NotFoundError, ValidationError
from app.database.session import get_db
from app.models.voice_bridge import BusinessProfile
from app.services.entitlement_service import require_feature

router = APIRouter(
    prefix="/voice-bridge",
    tags=["voice-bridge"],
    dependencies=[Depends(require_scopes(FeatureCode.VOICE_BRIDGE))],
)

# Languages verified against configured open-source STT/TTS/LLM capabilities
PROVIDER_LANGUAGE_CAPABILITIES: dict[str, list[str]] = {
    "faster_whisper": [
        "en",
        "hi",
        "ta",
        "te",
        "kn",
        "ml",
        "bn",
        "mr",
        "gu",
        "es",
        "fr",
        "de",
        "ja",
        "zh",
        "ar",
    ],
    "tiny_asr": ["en"],
    "sherpa_onnx": ["en", "hi", "ta", "te", "es", "fr", "de", "zh", "ja"],
    "vosk": ["en", "hi", "es", "fr", "de", "zh", "ja"],
    "moonshine": ["en"],
    "qwen3_asr": ["en", "hi", "ta", "te", "es", "fr", "de", "zh", "ja", "ar"],
    "whisper_cpp": ["en", "es", "fr", "de", "hi"],
    "groq": ["en", "hi", "ta", "te", "es", "fr", "de", "ja", "ar"],
    "sarvam": ["en", "hi", "ta", "te", "kn", "ml", "bn", "mr", "gu"],
    "piper": ["en", "hi", "es", "fr", "de"],
    "omni_voice": ["en", "hi", "ta", "te", "kn", "ml", "es", "fr", "de", "ja", "ar"],
}


class BusinessProfileCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    agent_id: str | None = None
    agent_identity: str = "Mithra Assistant"
    welcome_message: str = "Hello! How can I assist you today?"
    system_prompt: str = ""
    supported_languages: list[str] = Field(default_factory=lambda: ["en"])
    voice_by_language: dict[str, str] = Field(default_factory=lambda: {"en": "default"})
    business_hours: dict[str, Any] = Field(default_factory=dict)
    routing_rules: dict[str, Any] = Field(default_factory=dict)
    appointment_rules: dict[str, Any] = Field(default_factory=dict)
    crm_config: dict[str, Any] = Field(default_factory=dict)
    tool_permissions: list[str] = Field(default_factory=list)


class BusinessProfileUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=150)
    agent_id: str | None = None
    agent_identity: str | None = None
    welcome_message: str | None = None
    system_prompt: str | None = None
    supported_languages: list[str] | None = None
    is_active: bool | None = None


class BusinessProfileResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    organization_id: str
    agent_id: str | None = None
    name: str
    agent_identity: str
    welcome_message: str
    supported_languages: list[str]
    voice_by_language: dict[str, str]
    business_hours: dict[str, Any]
    routing_rules: dict[str, Any]
    is_active: bool


class RouteEvaluationRequest(BaseModel):
    profile_id: str
    detected_language: str = "en"
    department: str | None = None
    within_business_hours: bool = True


@router.get("/capabilities")
async def get_supported_capabilities(
    _ctx: AuthContext = Depends(require_feature(FeatureCode.VOICE_BRIDGE)),
) -> dict[str, Any]:
    """Return only languages supported by the currently active STT + TTS providers."""
    cfg = get_settings().providers
    stt_langs = set(PROVIDER_LANGUAGE_CAPABILITIES.get(cfg.stt_provider, ["en"]))
    tts_langs = set(PROVIDER_LANGUAGE_CAPABILITIES.get(cfg.tts_provider, ["en"]))
    intersection = sorted(stt_langs & tts_langs) or ["en"]
    return {
        "stt_provider": cfg.stt_provider,
        "tts_provider": cfg.tts_provider,
        "llm_provider": cfg.llm_provider,
        "supported_languages": intersection,
    }


@router.get("/profiles", response_model=list[BusinessProfileResponse])
async def list_business_profiles(
    ctx: AuthContext = Depends(require_feature(FeatureCode.VOICE_BRIDGE)),
    db: AsyncSession = Depends(get_db),
) -> list[BusinessProfileResponse]:
    rows = (
        (
            await db.execute(
                select(BusinessProfile).where(
                    BusinessProfile.organization_id == ctx.organization.id
                )
            )
        )
        .scalars()
        .all()
    )
    return [BusinessProfileResponse.model_validate(r) for r in rows]


@router.post("/profiles", response_model=BusinessProfileResponse, status_code=201)
async def create_business_profile(
    payload: BusinessProfileCreateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.VOICE_BRIDGE)),
    db: AsyncSession = Depends(get_db),
) -> BusinessProfileResponse:
    caps = await get_supported_capabilities(ctx)
    supported = set(caps["supported_languages"])
    unsupported = [lang for lang in payload.supported_languages if lang not in supported]
    if unsupported:
        raise ValidationError(
            f"Languages {unsupported} are not supported by active providers ({sorted(supported)})."
        )
    profile = BusinessProfile(organization_id=ctx.organization.id, **payload.model_dump())
    db.add(profile)
    await db.commit()
    await db.refresh(profile)
    return BusinessProfileResponse.model_validate(profile)


@router.patch("/profiles/{profile_id}", response_model=BusinessProfileResponse)
async def update_business_profile(
    profile_id: str,
    payload: BusinessProfileUpdateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.VOICE_BRIDGE)),
    db: AsyncSession = Depends(get_db),
) -> BusinessProfileResponse:
    profile = (
        await db.execute(
            select(BusinessProfile).where(
                BusinessProfile.id == profile_id,
                BusinessProfile.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if profile is None:
        raise NotFoundError("Business profile")
    if payload.supported_languages is not None:
        caps = await get_supported_capabilities(ctx)
        supported = set(caps["supported_languages"])
        unsupported = [lang for lang in payload.supported_languages if lang not in supported]
        if unsupported:
            raise ValidationError(f"Languages {unsupported} are not supported by active providers.")
    for field, val in payload.model_dump(exclude_none=True).items():
        setattr(profile, field, val)
    await db.commit()
    await db.refresh(profile)
    return BusinessProfileResponse.model_validate(profile)


@router.post("/route")
async def evaluate_call_route(
    payload: RouteEvaluationRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.VOICE_BRIDGE)),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    profile = (
        await db.execute(
            select(BusinessProfile).where(
                BusinessProfile.id == payload.profile_id,
                BusinessProfile.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if profile is None:
        raise NotFoundError("Business profile")

    if not payload.within_business_hours:
        return {
            "route": "after_hours_fallback",
            "agent_id": profile.agent_id,
            "voice": profile.voice_by_language.get(payload.detected_language, "default"),
            "handoff": profile.routing_rules.get("after_hours_handoff", False),
        }
    dept_routes = profile.routing_rules.get("departments", {})
    target_agent = dept_routes.get(payload.department) if payload.department else profile.agent_id
    return {
        "route": "department" if payload.department in dept_routes else "primary",
        "agent_id": target_agent or profile.agent_id,
        "language": payload.detected_language,
        "voice": profile.voice_by_language.get(payload.detected_language, "default"),
        "handoff": False,
    }
