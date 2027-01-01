"""Uptime Intelligence endpoints: websites, APIs, probes, incidents, status pages, alerts."""

import json
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthContext
from app.core.constants import FeatureCode
from app.core.errors import NotFoundError
from app.core.security import encrypt_secret
from app.database.session import get_db
from app.models.uptime import (
    Incident,
    MonitoredService,
    MonitoringResult,
    NotificationChannel,
    StatusPage,
)
from app.services.entitlement_service import require_feature
from app.services.uptime_service import (
    build_incident_ai_investigation,
    execute_service_probe,
    validate_monitor_url_ssrf,
)

router = APIRouter(prefix="/uptime", tags=["uptime"])


class MonitoredServiceCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    service_type: str = Field(default="website", pattern="^(website|api)$")
    target_url: str = Field(min_length=8, max_length=500)
    http_method: str = Field(default="GET", pattern="^(GET|POST|PUT|PATCH|DELETE)$")
    expected_status: int = Field(default=200, ge=100, le=599)
    expected_body_contains: str | None = None
    timeout_seconds: int = Field(default=10, ge=1, le=60)
    interval_seconds: int = Field(default=60, ge=15, le=3600)
    failure_threshold: int = Field(default=2, ge=1, le=10)
    headers: dict[str, str] | None = None
    request_body: str | None = None


class MonitoredServiceUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=150)
    target_url: str | None = Field(default=None, min_length=8, max_length=500)
    http_method: str | None = Field(default=None, pattern="^(GET|POST|PUT|PATCH|DELETE)$")
    expected_status: int | None = Field(default=None, ge=100, le=599)
    interval_seconds: int | None = Field(default=None, ge=15, le=3600)
    is_active: bool | None = None


class MonitoredServiceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    service_type: str
    target_url: str
    http_method: str
    expected_status: int
    timeout_seconds: int
    interval_seconds: int
    is_active: bool
    last_status: str
    last_checked_at: datetime | None = None
    ssl_expiry_at: datetime | None = None
    uptime_percentage: float


class StatusPageCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    slug: str = Field(min_length=2, max_length=160)
    is_public: bool = True
    service_ids: list[str] = Field(default_factory=list)
    maintenance_message: str | None = None


class NotificationChannelCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    channel_type: str = Field(pattern="^(email|webhook)$")
    config: dict[str, Any] = Field(default_factory=dict)
    events: list[str] = Field(default_factory=lambda: ["incident.opened", "incident.resolved"])


@router.get("/dashboard")
async def get_uptime_dashboard(
    ctx: AuthContext = Depends(require_feature(FeatureCode.UPTIME_WEBSITE)),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    services = (
        (
            await db.execute(
                select(MonitoredService).where(
                    MonitoredService.organization_id == ctx.organization.id
                )
            )
        )
        .scalars()
        .all()
    )
    incidents = (
        (
            await db.execute(
                select(Incident)
                .where(Incident.organization_id == ctx.organization.id)
                .order_by(Incident.started_at.desc())
                .limit(20)
            )
        )
        .scalars()
        .all()
    )
    websites = [s for s in services if s.service_type == "website"]
    apis = [s for s in services if s.service_type == "api"]
    healthy = sum(1 for s in services if s.last_status == "healthy")
    failed = sum(1 for s in services if s.last_status in {"down", "degraded"})
    active_incidents = sum(1 for i in incidents if i.status != "resolved")
    avg_uptime = (
        round(sum(s.uptime_percentage for s in services) / len(services), 2) if services else 100.0
    )
    return {
        "total_websites": len(websites),
        "total_apis": len(apis),
        "healthy_services": healthy,
        "failed_services": failed,
        "active_incidents": active_incidents,
        "availability_percentage": avg_uptime,
        "recent_incidents": [
            {
                "id": i.id,
                "service_id": i.service_id,
                "title": i.title,
                "status": i.status,
                "severity": i.severity,
                "started_at": i.started_at,
                "resolved_at": i.resolved_at,
            }
            for i in incidents
        ],
    }


@router.get("/services", response_model=list[MonitoredServiceResponse])
async def list_monitored_services(
    ctx: AuthContext = Depends(require_feature(FeatureCode.UPTIME_WEBSITE)),
    db: AsyncSession = Depends(get_db),
) -> list[MonitoredServiceResponse]:
    rows = (
        (
            await db.execute(
                select(MonitoredService).where(
                    MonitoredService.organization_id == ctx.organization.id
                )
            )
        )
        .scalars()
        .all()
    )
    return [MonitoredServiceResponse.model_validate(r) for r in rows]


@router.post("/services", response_model=MonitoredServiceResponse, status_code=201)
async def create_monitored_service(
    payload: MonitoredServiceCreateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.UPTIME_WEBSITE)),
    db: AsyncSession = Depends(get_db),
) -> MonitoredServiceResponse:
    validate_monitor_url_ssrf(payload.target_url)
    svc = MonitoredService(
        organization_id=ctx.organization.id,
        name=payload.name.strip(),
        service_type=payload.service_type,
        target_url=payload.target_url.strip(),
        http_method=payload.http_method,
        expected_status=payload.expected_status,
        expected_body_contains=payload.expected_body_contains,
        timeout_seconds=payload.timeout_seconds,
        interval_seconds=payload.interval_seconds,
        failure_threshold=payload.failure_threshold,
        encrypted_headers=encrypt_secret(json.dumps(payload.headers)) if payload.headers else None,
        request_body=payload.request_body,
    )
    db.add(svc)
    await db.commit()
    await db.refresh(svc)
    return MonitoredServiceResponse.model_validate(svc)


@router.patch("/services/{service_id}", response_model=MonitoredServiceResponse)
async def update_monitored_service(
    service_id: str,
    payload: MonitoredServiceUpdateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.UPTIME_WEBSITE)),
    db: AsyncSession = Depends(get_db),
) -> MonitoredServiceResponse:
    svc = (
        await db.execute(
            select(MonitoredService).where(
                MonitoredService.id == service_id,
                MonitoredService.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if svc is None:
        raise NotFoundError("Monitored service")
    if payload.target_url is not None:
        validate_monitor_url_ssrf(payload.target_url)
    for field, val in payload.model_dump(exclude_none=True).items():
        setattr(svc, field, val)
    await db.commit()
    await db.refresh(svc)
    return MonitoredServiceResponse.model_validate(svc)


@router.post("/services/{service_id}/check")
async def run_service_check(
    service_id: str,
    ctx: AuthContext = Depends(require_feature(FeatureCode.UPTIME_WEBSITE)),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    svc = (
        await db.execute(
            select(MonitoredService).where(
                MonitoredService.id == service_id,
                MonitoredService.organization_id == ctx.organization.id,
            )
        )
    ).scalar_one_or_none()
    if svc is None:
        raise NotFoundError("Monitored service")
    res = await execute_service_probe(db, svc)
    return {
        "id": res.id,
        "service_id": res.service_id,
        "status": res.status,
        "http_status_code": res.http_status_code,
        "response_time_ms": res.response_time_ms,
        "ssl_valid": res.ssl_valid,
        "ssl_days_remaining": res.ssl_days_remaining,
        "error_message": res.error_message,
    }


@router.post("/incidents/{incident_id}/investigate")
async def investigate_incident(
    incident_id: str,
    ctx: AuthContext = Depends(require_feature(FeatureCode.UPTIME_WEBSITE)),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    incident = (
        await db.execute(
            select(Incident).where(
                Incident.id == incident_id, Incident.organization_id == ctx.organization.id
            )
        )
    ).scalar_one_or_none()
    if incident is None:
        raise NotFoundError("Incident")
    service = (
        await db.execute(select(MonitoredService).where(MonitoredService.id == incident.service_id))
    ).scalar_one()
    recent = (
        (
            await db.execute(
                select(MonitoringResult)
                .where(MonitoringResult.service_id == service.id)
                .order_by(MonitoringResult.created_at.desc())
                .limit(5)
            )
        )
        .scalars()
        .all()
    )
    analysis = build_incident_ai_investigation(service, incident, list(recent))
    incident.ai_analysis_json = analysis
    await db.commit()
    return analysis


@router.post("/status-pages", status_code=201)
async def create_status_page(
    payload: StatusPageCreateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.UPTIME_WEBSITE)),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    page = StatusPage(organization_id=ctx.organization.id, **payload.model_dump())
    db.add(page)
    await db.commit()
    await db.refresh(page)
    return {"id": page.id, "name": page.name, "slug": page.slug, "is_public": page.is_public}


@router.get("/public/{slug}")
async def get_public_status_page(slug: str, db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """Public status page endpoint exposing only sanitized availability status."""
    page = (
        await db.execute(select(StatusPage).where(StatusPage.slug == slug))
    ).scalar_one_or_none()
    if page is None or not page.is_public:
        raise NotFoundError("Status page")
    stmt = select(MonitoredService).where(MonitoredService.organization_id == page.organization_id)
    if page.service_ids:
        stmt = stmt.where(MonitoredService.id.in_(page.service_ids))
    services = (await db.execute(stmt)).scalars().all()
    return {
        "name": page.name,
        "slug": page.slug,
        "maintenance_message": page.maintenance_message,
        "services": [
            {
                "name": s.name,
                "status": s.last_status,
                "uptime_percentage": s.uptime_percentage,
                "last_checked_at": s.last_checked_at,
            }
            for s in services
        ],
    }


@router.post("/notifications/channels", status_code=201)
async def create_notification_channel(
    payload: NotificationChannelCreateRequest,
    ctx: AuthContext = Depends(require_feature(FeatureCode.UPTIME_WEBSITE)),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    ch = NotificationChannel(
        organization_id=ctx.organization.id,
        name=payload.name,
        channel_type=payload.channel_type,
        encrypted_config=encrypt_secret(json.dumps(payload.config)),
        events=payload.events,
    )
    db.add(ch)
    await db.commit()
    await db.refresh(ch)
    return {"id": ch.id, "name": ch.name, "channel_type": ch.channel_type, "events": ch.events}
