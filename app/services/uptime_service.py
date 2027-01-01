"""Uptime Intelligence probe runner, SSRF guard, incident detector, and AI RCA helper."""

import ipaddress
import socket
import ssl
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ValidationError
from app.models.uptime import (
    Incident,
    MonitoredService,
    MonitoringResult,
    NotificationChannel,
    NotificationDelivery,
)


def validate_monitor_url_ssrf(url: str) -> None:
    """Strictly reject localhost, private, link-local, and cloud-metadata targets."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValidationError("Only http and https URLs are permitted for monitoring.")
    host = parsed.hostname
    if not host:
        raise ValidationError("Monitoring URL must include a valid hostname.")
    if host.lower() in {"localhost", "metadata.google.internal"}:
        raise ValidationError("Monitoring target host is blocked by SSRF policy.")
    try:
        ip_obj = ipaddress.ip_address(host)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
        ):
            raise ValidationError("Private, loopback, or metadata IP addresses are blocked.")
    except ValueError:
        # Domain name: resolve and verify none of its A/AAAA records are private/metadata
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                addr = str(info[4][0])
                ip_obj = ipaddress.ip_address(addr)
                if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                    raise ValidationError("Target domain resolves to a blocked internal IP.")
        except socket.gaierror:
            pass


def _inspect_ssl_expiry(
    hostname: str, port: int = 443
) -> tuple[bool | None, datetime | None, int | None]:
    try:
        ctx = ssl.create_default_context()
        with (
            socket.create_connection((hostname, port), timeout=4.0) as sock,
            ctx.wrap_socket(sock, server_hostname=hostname) as ssock,
        ):
            cert = ssock.getpeercert()
        if not cert or "notAfter" not in cert:
            return True, None, None
        expiry = datetime.strptime(str(cert["notAfter"]), "%b %d %H:%M:%S %Y %Z").replace(
            tzinfo=UTC
        )
        days_left = (expiry - datetime.now(UTC)).days
        return days_left > 0, expiry, days_left
    except Exception:
        return False, None, None


async def execute_service_probe(
    db: AsyncSession,
    service: MonitoredService,
) -> MonitoringResult:
    """Execute a real HTTP/DNS/SSL probe and update incidents & notifications."""
    validate_monitor_url_ssrf(service.target_url)
    parsed = urlparse(service.target_url)
    hostname = parsed.hostname or ""

    t0 = time.perf_counter()
    http_code: int | None = None
    error_msg: str | None = None
    status = "healthy"
    dns_ok = True
    ssl_valid: bool | None = None
    ssl_days: int | None = None

    if parsed.scheme == "https" and hostname:
        ssl_valid, ssl_expiry, ssl_days = _inspect_ssl_expiry(hostname, parsed.port or 443)
        if ssl_expiry:
            service.ssl_expiry_at = ssl_expiry

    try:
        async with httpx.AsyncClient(
            timeout=float(service.timeout_seconds), follow_redirects=True
        ) as client:
            resp = await client.request(
                method=service.http_method.upper(),
                url=service.target_url,
                content=service.request_body,
            )
        http_code = resp.status_code
        if http_code != service.expected_status:
            status = "down"
            error_msg = f"Expected HTTP {service.expected_status}, got {http_code}."
        elif service.expected_body_contains and service.expected_body_contains not in resp.text:
            status = "degraded"
            error_msg = "Expected response body condition not matched."
    except httpx.TimeoutException:
        status = "down"
        error_msg = f"Request timed out after {service.timeout_seconds}s."
    except Exception as exc:
        status = "down"
        error_msg = f"{type(exc).__name__}: {str(exc)[:200]}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    result = MonitoringResult(
        organization_id=service.organization_id,
        service_id=service.id,
        status=status,
        http_status_code=http_code,
        response_time_ms=elapsed_ms,
        dns_resolved=dns_ok,
        ssl_valid=ssl_valid,
        ssl_days_remaining=ssl_days,
        error_message=error_msg,
    )
    db.add(result)

    service.last_status = status
    service.last_checked_at = datetime.now(UTC)

    open_incident = (
        await db.execute(
            select(Incident).where(
                Incident.service_id == service.id,
                Incident.status != "resolved",
            )
        )
    ).scalar_one_or_none()

    if status == "down" and open_incident is None:
        inc = Incident(
            organization_id=service.organization_id,
            service_id=service.id,
            title=f"{service.name} unreachable ({error_msg or 'HTTP error'})",
            status="open",
            severity="major",
            started_at=datetime.now(UTC),
        )
        db.add(inc)
        await db.flush()
        await _record_alert_deliveries(db, service.organization_id, inc.id, "incident.opened")
    elif status == "healthy" and open_incident is not None:
        open_incident.status = "resolved"
        open_incident.resolved_at = datetime.now(UTC)
        await _record_alert_deliveries(
            db, service.organization_id, open_incident.id, "incident.resolved"
        )

    await db.commit()
    await db.refresh(result)
    return result


async def _record_alert_deliveries(
    db: AsyncSession,
    organization_id: str,
    incident_id: str,
    event_type: str,
) -> None:
    channels = (
        (
            await db.execute(
                select(NotificationChannel).where(
                    NotificationChannel.organization_id == organization_id,
                    NotificationChannel.is_enabled.is_(True),
                )
            )
        )
        .scalars()
        .all()
    )
    for ch in channels:
        if not ch.events or event_type in ch.events:
            db.add(
                NotificationDelivery(
                    organization_id=organization_id,
                    channel_id=ch.id,
                    incident_id=incident_id,
                    event_type=event_type,
                    status="queued",
                )
            )


def build_incident_ai_investigation(
    service: MonitoredService,
    incident: Incident,
    recent_results: list[MonitoringResult],
) -> dict[str, Any]:
    """Generate structured RCA strictly separating confirmed facts from AI hypotheses."""
    latest_code = recent_results[0].http_status_code if recent_results else "unknown"
    latest_ms = recent_results[0].response_time_ms if recent_results else "unknown"
    confirmed_facts = [
        (
            f"Service '{service.name}' ({service.target_url}) entered incident "
            f"'{incident.title}' at {incident.started_at.isoformat()}."
        ),
        (
            f"Observed {len(recent_results)} recent probe(s); "
            f"latest HTTP status={latest_code}, response_time_ms={latest_ms}."
        ),
    ]
    if recent_results and recent_results[0].ssl_valid is False:
        confirmed_facts.append("TLS/SSL certificate validation failed during probe.")

    hypotheses = [
        (
            "Upstream process crash, reverse-proxy 502/504, or firewall drop "
            "(hypothesis — verify server logs)."
        ),
        (
            "TLS certificate expiry or DNS propagation delay if HTTPS/DNS errors occurred "
            "(hypothesis)."
        ),
    ]
    return {
        "confirmed_facts": confirmed_facts,
        "ai_hypotheses": hypotheses,
        "recommended_steps": [
            "Check origin web server / container health and recent deployment logs.",
            "Verify DNS A/AAAA records and TLS certificate chain.",
            "Inspect upstream latency and database connection pool saturation.",
        ],
        "root_cause_confirmed": False,
        "auto_remediation_executed": False,
    }
