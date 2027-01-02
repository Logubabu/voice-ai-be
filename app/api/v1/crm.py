"""Provider-independent CRM contacts synchronization endpoints."""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext, require_scopes
from app.core.constants import FeatureCode
from app.core.errors import NotFoundError
from app.database.session import get_db
from app.models.crm import CrmContact
from app.services.entitlement_service import require_feature

router = APIRouter(
    prefix="/crm",
    tags=["crm"],
    dependencies=[Depends(require_scopes(FeatureCode.CRM))],
)


class CrmContactCreateRequest(BaseModel):
    crm_provider: str = "local"  # local | twenty_crm | suitecrm | espocrm
    external_id: str | None = None
    full_name: str = Field(min_length=1, max_length=150)
    email: str | None = None
    phone: str | None = None
    company: str | None = None
    lead_status: str = "new"
    tags: list[str] = Field(default_factory=list)
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class CrmContactUpdateRequest(BaseModel):
    crm_provider: str | None = None
    full_name: str | None = Field(default=None, min_length=1, max_length=150)
    email: str | None = None
    phone: str | None = None
    company: str | None = None
    lead_status: str | None = None


class CrmContactResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    crm_provider: str
    external_id: str | None = None
    full_name: str
    email: str | None = None
    phone: str | None = None
    company: str | None = None
    lead_status: str
    tags: list[str]
    created_at: datetime


@router.get("/contacts", response_model=list[CrmContactResponse])
async def list_crm_contacts(
    ctx: AuthContext = Depends(require_feature(FeatureCode.CRM)),
    db: AsyncSession = Depends(get_db),
) -> list[CrmContactResponse]:
    rows = (
        (
            await db.execute(
                select(CrmContact)
                .where(CrmContact.organization_id == ctx.organization.id)
                .order_by(CrmContact.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    return [CrmContactResponse.model_validate(r) for r in rows]


@router.post("/contacts", response_model=CrmContactResponse, status_code=201)
async def create_crm_contact(
    payload: CrmContactCreateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.CRM)),
    db: AsyncSession = Depends(get_db),
) -> CrmContactResponse:
    contact = CrmContact(organization_id=ctx.organization.id, **payload.model_dump())
    db.add(contact)
    await db.commit()
    await db.refresh(contact)
    return CrmContactResponse.model_validate(contact)


@router.patch("/contacts/{contact_id}", response_model=CrmContactResponse)
async def update_crm_contact(
    contact_id: str,
    payload: CrmContactUpdateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.CRM)),
    db: AsyncSession = Depends(get_db),
) -> CrmContactResponse:
    contact = (
        await db.execute(
            select(CrmContact).where(
                CrmContact.id == contact_id, CrmContact.organization_id == ctx.organization.id
            )
        )
    ).scalar_one_or_none()
    if contact is None:
        raise NotFoundError("CRM contact")
    for field, val in payload.model_dump(exclude_none=True).items():
        setattr(contact, field, val)
    await db.commit()
    await db.refresh(contact)
    return CrmContactResponse.model_validate(contact)


@router.patch("/contacts/{contact_id}/status", response_model=CrmContactResponse)
async def update_lead_status(
    contact_id: str,
    lead_status: str,
    ctx: AuthContext = Depends(require_feature(FeatureCode.CRM)),
    db: AsyncSession = Depends(get_db),
) -> CrmContactResponse:
    contact = (
        await db.execute(
            select(CrmContact).where(
                CrmContact.id == contact_id, CrmContact.organization_id == ctx.organization.id
            )
        )
    ).scalar_one_or_none()
    if contact is None:
        raise NotFoundError("CRM contact")
    contact.lead_status = lead_status
    await db.commit()
    await db.refresh(contact)
    return CrmContactResponse.model_validate(contact)
