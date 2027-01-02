"""AI Voice Calling & Sales Agent endpoints (inbound, outbound, campaigns, contacts, summaries)."""

import math
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext, get_auth_context, require_scopes
from app.core.constants import FeatureCode, UsageCategory
from app.core.errors import ForbiddenError, NotFoundError
from app.database.session import get_db
from app.models.telecalling import CallCampaign, CallContact, CallRecord, CallSummary
from app.services.entitlement_service import require_feature
from app.services.usage_service import UsageMeteringService

router = APIRouter(
    prefix="/telecalling",
    tags=["telecalling"],
    dependencies=[
        Depends(
            require_scopes(
                FeatureCode.TELECALLING,
                FeatureCode.TELECALLING_INCOMING,
                FeatureCode.TELECALLING_OUTGOING,
            )
        )
    ],
)


class CampaignCreateRequest(BaseModel):
    agent_id: str
    name: str = Field(min_length=2, max_length=150)
    schedule_config: dict[str, Any] = Field(default_factory=dict)
    retry_policy: dict[str, Any] = Field(
        default_factory=lambda: {"max_attempts": 3, "delay_minutes": 60}
    )
    consent_required: bool = True
    allowed_destinations: list[str] = Field(default_factory=list)


class CampaignUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=150)
    status: str | None = None
    consent_required: bool | None = None
    allowed_destinations: list[str] | None = None


class ContactUpdateRequest(BaseModel):
    phone_number: str | None = Field(default=None, min_length=5, max_length=32)
    full_name: str | None = None
    email: str | None = None
    opt_out: bool | None = None


class CampaignResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    agent_id: str
    name: str
    status: str
    consent_required: bool
    allowed_destinations: list[str]
    created_at: datetime


class ContactCreateRequest(BaseModel):
    campaign_id: str | None = None
    phone_number: str = Field(min_length=5, max_length=32)
    full_name: str = ""
    email: str | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class ContactResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    campaign_id: str | None = None
    phone_number: str
    full_name: str
    email: str | None = None
    opt_out: bool
    attempts: int
    last_outcome: str | None = None


class CallInitiateRequest(BaseModel):
    agent_id: str | None = None
    campaign_id: str | None = None
    contact_id: str | None = None
    caller_number: str = ""
    callee_number: str = ""
    provider: str = "sip"
    consent_verified: bool = True
    recording_consent: bool = False


class CallCompleteRequest(BaseModel):
    status: str = "completed"
    duration_seconds: float = Field(ge=0.0)
    lead_status: str = "qualified"
    intent: str = "product_inquiry"
    outcome: str = "connected"
    summary_text: str = ""
    key_points: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    sentiment: str = "positive"
    lead_qualification_result: str = "qualified"


class CallRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    agent_id: str | None = None
    campaign_id: str | None = None
    direction: str
    status: str
    caller_number: str
    callee_number: str
    provider: str
    duration_seconds: float
    billable_minutes: float
    consent_verified: bool
    recording_consent: bool
    lead_status: str
    intent: str | None = None
    outcome: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    created_at: datetime


@router.get("/campaigns", response_model=list[CampaignResponse])
async def list_campaigns(
    ctx: AuthContext = Depends(require_feature(FeatureCode.TELECALLING)),
    db: AsyncSession = Depends(get_db),
) -> list[CampaignResponse]:
    rows = (
        (
            await db.execute(
                select(CallCampaign)
                .where(CallCampaign.organization_id == ctx.organization.id)
                .order_by(CallCampaign.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    return [CampaignResponse.model_validate(r) for r in rows]


@router.post("/campaigns", response_model=CampaignResponse, status_code=201)
async def create_campaign(
    payload: CampaignCreateRequest,
    ctx: AuthContext = Depends(
        require_feature(FeatureCode.TELECALLING_OUTGOING, UsageCategory.TELECALLING)
    ),
    db: AsyncSession = Depends(get_db),
) -> CampaignResponse:
    campaign = CallCampaign(organization_id=ctx.organization.id, **payload.model_dump())
    db.add(campaign)
    await db.commit()
    await db.refresh(campaign)
    return CampaignResponse.model_validate(campaign)


@router.patch("/campaigns/{campaign_id}", response_model=CampaignResponse)
async def update_campaign(
    campaign_id: str,
    payload: CampaignUpdateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.TELECALLING_OUTGOING)),
    db: AsyncSession = Depends(get_db),
) -> CampaignResponse:
    campaign = (
        await db.execute(
            select(CallCampaign).where(
                CallCampaign.id == campaign_id,
                CallCampaign.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if campaign is None:
        raise NotFoundError("Call campaign")
    for field, val in payload.model_dump(exclude_none=True).items():
        setattr(campaign, field, val)
    await db.commit()
    await db.refresh(campaign)
    return CampaignResponse.model_validate(campaign)


@router.post("/campaigns/{campaign_id}/status", response_model=CampaignResponse)
async def set_campaign_status(
    campaign_id: str,
    status: str = Query(..., pattern="^(running|paused|completed)$"),
    ctx: AuthContext = Depends(require_feature(FeatureCode.TELECALLING_OUTGOING)),
    db: AsyncSession = Depends(get_db),
) -> CampaignResponse:
    campaign = (
        await db.execute(
            select(CallCampaign).where(
                CallCampaign.id == campaign_id,
                CallCampaign.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if campaign is None:
        raise NotFoundError("Call campaign")
    campaign.status = status
    await db.commit()
    await db.refresh(campaign)
    return CampaignResponse.model_validate(campaign)


@router.get("/contacts", response_model=list[ContactResponse])
async def list_contacts(
    ctx: AuthContext = Depends(require_feature(FeatureCode.TELECALLING)),
    db: AsyncSession = Depends(get_db),
) -> list[ContactResponse]:
    rows = (
        (
            await db.execute(
                select(CallContact).where(CallContact.organization_id == ctx.organization.id)
            )
        )
        .scalars()
        .all()
    )
    return [ContactResponse.model_validate(r) for r in rows]


@router.post("/contacts", response_model=ContactResponse, status_code=201)
async def create_contact(
    payload: ContactCreateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.TELECALLING)),
    db: AsyncSession = Depends(get_db),
) -> ContactResponse:
    contact = CallContact(organization_id=ctx.organization.id, **payload.model_dump())
    db.add(contact)
    await db.commit()
    await db.refresh(contact)
    return ContactResponse.model_validate(contact)


@router.patch("/contacts/{contact_id}", response_model=ContactResponse)
async def update_contact(
    contact_id: str,
    payload: ContactUpdateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.TELECALLING)),
    db: AsyncSession = Depends(get_db),
) -> ContactResponse:
    contact = (
        await db.execute(
            select(CallContact).where(
                CallContact.id == contact_id, CallContact.organization_id == ctx.organization.id
            )
        )
    ).scalar_one_or_none()
    if contact is None:
        raise NotFoundError("Call contact")
    for field, val in payload.model_dump(exclude_none=True).items():
        setattr(contact, field, val)
    await db.commit()
    await db.refresh(contact)
    return ContactResponse.model_validate(contact)


@router.post("/contacts/{contact_id}/opt-out", response_model=ContactResponse)
async def opt_out_contact(
    contact_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
) -> ContactResponse:
    contact = (
        await db.execute(
            select(CallContact).where(
                CallContact.id == contact_id, CallContact.organization_id == ctx.organization.id
            )
        )
    ).scalar_one_or_none()
    if contact is None:
        raise NotFoundError("Call contact")
    contact.opt_out = True
    await db.commit()
    await db.refresh(contact)
    return ContactResponse.model_validate(contact)


@router.post("/incoming", response_model=CallRecordResponse, status_code=201)
async def receive_incoming_call(
    payload: CallInitiateRequest,
    ctx: AuthContext = Depends(
        require_feature(FeatureCode.TELECALLING_INCOMING, UsageCategory.TELECALLING)
    ),
    db: AsyncSession = Depends(get_db),
) -> CallRecordResponse:
    call = CallRecord(
        organization_id=ctx.organization.id,
        agent_id=payload.agent_id,
        direction="inbound",
        status="connected",
        caller_number=payload.caller_number,
        callee_number=payload.callee_number,
        provider=payload.provider,
        consent_verified=payload.consent_verified,
        recording_consent=payload.recording_consent,
        started_at=datetime.now(UTC),
    )
    db.add(call)
    await db.commit()
    await db.refresh(call)
    return CallRecordResponse.model_validate(call)


@router.post("/outgoing", response_model=CallRecordResponse, status_code=201)
async def initiate_outgoing_call(
    payload: CallInitiateRequest,
    ctx: AuthContext = Depends(
        require_feature(FeatureCode.TELECALLING_OUTGOING, UsageCategory.TELECALLING)
    ),
    db: AsyncSession = Depends(get_db),
) -> CallRecordResponse:
    if not payload.consent_verified:
        raise ForbiddenError("Outbound calling requires verified consent.")
    if payload.contact_id:
        contact = (
            await db.execute(
                select(CallContact).where(
                    CallContact.id == payload.contact_id,
                    CallContact.organization_id == ctx.organization.id,
                )
            )
        ).scalar_one_or_none()
        if contact and contact.opt_out:
            raise ForbiddenError("Contact has opted out of telecalling.")
        if contact:
            contact.attempts += 1

    call = CallRecord(
        organization_id=ctx.organization.id,
        agent_id=payload.agent_id,
        campaign_id=payload.campaign_id,
        contact_id=payload.contact_id,
        direction="outbound",
        status="ringing",
        caller_number=payload.caller_number,
        callee_number=payload.callee_number,
        provider=payload.provider,
        consent_verified=payload.consent_verified,
        recording_consent=payload.recording_consent,
        started_at=datetime.now(UTC),
    )
    db.add(call)
    await db.commit()
    await db.refresh(call)
    return CallRecordResponse.model_validate(call)


@router.post("/calls/{call_id}/complete", response_model=CallRecordResponse)
async def complete_call(
    call_id: str,
    payload: CallCompleteRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.TELECALLING, UsageCategory.TELECALLING)),
    db: AsyncSession = Depends(get_db),
) -> CallRecordResponse:
    call = (
        await db.execute(
            select(CallRecord).where(
                CallRecord.id == call_id, CallRecord.organization_id == ctx.organization.id
            )
        )
    ).scalar_one_or_none()
    if call is None:
        raise NotFoundError("Call record")

    billable_minutes = round(math.ceil(payload.duration_seconds / 6.0) / 10.0, 2)
    call.status = payload.status
    call.duration_seconds = payload.duration_seconds
    call.billable_minutes = billable_minutes
    call.lead_status = payload.lead_status
    call.intent = payload.intent
    call.outcome = payload.outcome
    call.ended_at = datetime.now(UTC)

    summary = CallSummary(
        organization_id=ctx.organization.id,
        call_record_id=call.id,
        summary_text=payload.summary_text or f"Call {payload.outcome} ({payload.intent}).",
        customer_intent=payload.intent,
        key_points=payload.key_points,
        sentiment=payload.sentiment,
        action_items=payload.action_items,
        lead_qualification_result=payload.lead_qualification_result,
    )
    db.add(summary)

    await UsageMeteringService.record_event(
        db,
        organization_id=ctx.organization.id,
        user_id=ctx.user_id,
        api_key_id=ctx.api_key_id,
        agent_id=call.agent_id,
        session_id=call.id,
        category=UsageCategory.TELECALLING,
        operation=f"call.{call.direction}",
        provider=call.provider,
        quantity=billable_minutes,
        unit="billable_minutes",
        duration_seconds=payload.duration_seconds,
        status="success" if payload.status == "completed" else "failed",
        idempotency_key=f"telecalling:{call.id}",
    )
    await db.commit()
    await db.refresh(call)
    return CallRecordResponse.model_validate(call)


@router.get("/calls", response_model=list[CallRecordResponse])
async def list_calls(
    direction: str | None = Query(default=None),
    ctx: AuthContext = Depends(require_feature(FeatureCode.TELECALLING)),
    db: AsyncSession = Depends(get_db),
) -> list[CallRecordResponse]:
    stmt = select(CallRecord).where(CallRecord.organization_id == ctx.organization.id)
    if direction:
        stmt = stmt.where(CallRecord.direction == direction)
    rows = (
        (await db.execute(stmt.order_by(CallRecord.created_at.desc()).limit(100))).scalars().all()
    )
    return [CallRecordResponse.model_validate(r) for r in rows]
