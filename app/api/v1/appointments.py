"""Appointment booking and calendar provider abstraction endpoints."""

from datetime import datetime

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext
from app.core.constants import FeatureCode
from app.core.errors import NotFoundError
from app.database.session import get_db
from app.models.crm import Appointment
from app.services.entitlement_service import require_feature

router = APIRouter(prefix="/appointments", tags=["appointments"])


async def _get_org_appointment(
    db: AsyncSession, appointment_id: str, organization_id: str
) -> Appointment:
    appt = (
        await db.execute(
            select(Appointment).where(
                Appointment.id == appointment_id,
                Appointment.organization_id == organization_id,
            )
        )
    ).scalar_one_or_none()
    if appt is None:
        raise NotFoundError("Appointment")
    return appt


class AppointmentCreateRequest(BaseModel):
    agent_id: str | None = None
    contact_id: str | None = None
    call_record_id: str | None = None
    title: str = Field(min_length=2, max_length=200)
    start_time: datetime
    end_time: datetime
    timezone: str = "UTC"
    calendar_provider: str = "local"
    notes: str = ""


class AppointmentRescheduleRequest(BaseModel):
    start_time: datetime
    end_time: datetime
    timezone: str | None = None


class AppointmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    agent_id: str | None = None
    contact_id: str | None = None
    title: str
    start_time: datetime
    end_time: datetime
    timezone: str
    status: str
    calendar_provider: str
    notes: str
    created_at: datetime


@router.get("/", response_model=list[AppointmentResponse])
async def list_appointments(
    ctx: AuthContext = Depends(require_feature(FeatureCode.APPOINTMENTS)),
    db: AsyncSession = Depends(get_db),
) -> list[AppointmentResponse]:
    rows = (
        (
            await db.execute(
                select(Appointment)
                .where(Appointment.organization_id == ctx.organization.id)
                .order_by(Appointment.start_time.asc())
            )
        )
        .scalars()
        .all()
    )
    return [AppointmentResponse.model_validate(r) for r in rows]


@router.post("/", response_model=AppointmentResponse, status_code=201)
async def book_appointment(
    payload: AppointmentCreateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.APPOINTMENTS)),
    db: AsyncSession = Depends(get_db),
) -> AppointmentResponse:
    appt = Appointment(organization_id=ctx.organization.id, **payload.model_dump())
    db.add(appt)
    await db.commit()
    await db.refresh(appt)
    return AppointmentResponse.model_validate(appt)


@router.post("/{appointment_id}/cancel", response_model=AppointmentResponse)
async def cancel_appointment(
    appointment_id: str,
    ctx: AuthContext = Depends(require_feature(FeatureCode.APPOINTMENTS)),
    db: AsyncSession = Depends(get_db),
) -> AppointmentResponse:
    appt = await _get_org_appointment(db, appointment_id, ctx.organization.id)
    appt.status = "cancelled"
    await db.commit()
    await db.refresh(appt)
    return AppointmentResponse.model_validate(appt)


@router.post("/{appointment_id}/reschedule", response_model=AppointmentResponse)
async def reschedule_appointment(
    appointment_id: str,
    payload: AppointmentRescheduleRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.APPOINTMENTS)),
    db: AsyncSession = Depends(get_db),
) -> AppointmentResponse:
    appt = await _get_org_appointment(db, appointment_id, ctx.organization.id)
    appt.start_time = payload.start_time
    appt.end_time = payload.end_time
    if payload.timezone:
        appt.timezone = payload.timezone
    appt.status = "rescheduled"
    await db.commit()
    await db.refresh(appt)
    return AppointmentResponse.model_validate(appt)
