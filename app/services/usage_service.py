"""Centralized idempotent 4-category usage metering and quota enforcement service."""

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import EntitlementStatus, UsageCategory
from app.models.entitlements import UsageAggregate, UsageEvent
from app.models.platform import Subscription


def current_period_key(now: datetime | None = None) -> str:
    """Return UTC calendar month period key (YYYY-MM)."""
    dt = now or datetime.now(UTC)
    return dt.strftime("%Y-%m")


class UsageMeteringService:
    """Records immutable idempotent usage events and maintains fast period rollups."""

    @staticmethod
    async def record_event(
        db: AsyncSession,
        *,
        organization_id: str,
        category: str,
        operation: str,
        quantity: float,
        unit: str,
        user_id: str | None = None,
        api_key_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        provider: str = "local",
        model: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        characters_count: int = 0,
        duration_seconds: float = 0.0,
        status: str = "success",
        request_id: str | None = None,
        idempotency_key: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> UsageEvent | None:
        """Persist a deduplicated usage event and update UsageAggregate."""
        idem_key = idempotency_key or str(uuid4())
        req_id = request_id or str(uuid4())
        event = UsageEvent(
            organization_id=organization_id,
            user_id=user_id,
            api_key_id=api_key_id,
            agent_id=agent_id,
            session_id=session_id,
            category=category,
            operation=operation,
            provider=provider,
            model=model,
            quantity=quantity,
            unit=unit,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            characters_count=characters_count,
            duration_seconds=duration_seconds,
            status=status,
            request_id=req_id,
            idempotency_key=idem_key,
            metadata_json=metadata or {},
        )
        try:
            async with db.begin_nested():
                db.add(event)
                await db.flush()
        except IntegrityError:
            # Duplicate idempotency_key: skip double-counting
            return None

        period = current_period_key()
        agg = (
            await db.execute(
                select(UsageAggregate).where(
                    UsageAggregate.organization_id == organization_id,
                    UsageAggregate.user_id == user_id,
                    UsageAggregate.api_key_id == api_key_id,
                    UsageAggregate.category == category,
                    UsageAggregate.period_key == period,
                )
            )
        ).scalar_one_or_none()
        if agg is None:
            agg = UsageAggregate(
                organization_id=organization_id,
                user_id=user_id,
                api_key_id=api_key_id,
                category=category,
                period_key=period,
                unit=unit,
                total_quantity=0.0,
                total_requests=0,
                failed_requests=0,
                total_input_tokens=0,
                total_output_tokens=0,
                total_characters=0,
                total_duration_seconds=0.0,
            )
            db.add(agg)

        agg.total_quantity += quantity
        agg.total_requests += 1
        if status != "success":
            agg.failed_requests += 1
        agg.total_input_tokens += input_tokens
        agg.total_output_tokens += output_tokens
        agg.total_characters += characters_count
        agg.total_duration_seconds += duration_seconds
        await db.flush()
        return event

    @staticmethod
    async def get_consumed_for_category(
        db: AsyncSession,
        organization_id: str,
        category: str,
        period_key: str | None = None,
    ) -> float:
        """Return total consumed quantity for an organization + category in the period."""
        period = period_key or current_period_key()
        total = (
            await db.execute(
                select(func.coalesce(func.sum(UsageAggregate.total_quantity), 0.0)).where(
                    UsageAggregate.organization_id == organization_id,
                    UsageAggregate.category == category,
                    UsageAggregate.period_key == period,
                )
            )
        ).scalar_one()
        return float(total or 0.0)

    @staticmethod
    async def check_category_quota(
        db: AsyncSession,
        organization_id: str,
        category: str,
    ) -> tuple[bool, float | None, str | None]:
        """Check whether organization has remaining quota for the requested category."""
        sub = (
            await db.execute(
                select(Subscription).where(Subscription.organization_id == organization_id)
            )
        ).scalar_one_or_none()
        if sub is None:
            return True, None, None

        if sub.status in {
            EntitlementStatus.EXPIRED,
            EntitlementStatus.SUSPENDED,
            EntitlementStatus.REVOKED,
            EntitlementStatus.EXHAUSTED,
        }:
            return False, 0.0, f"Subscription is {sub.status}."

        if sub.current_period_end and sub.current_period_end.replace(tzinfo=UTC) < datetime.now(
            UTC
        ):
            return False, 0.0, "Subscription period has expired."

        if sub.included_categories and category not in sub.included_categories:
            return False, 0.0, f"Category '{category}' is not included in active subscription."

        limit = sub.category_quotas.get(category)
        if limit is None:
            return True, None, None

        consumed = await UsageMeteringService.get_consumed_for_category(
            db, organization_id, category
        )
        remaining = max(0.0, float(limit) - consumed)
        if consumed >= float(limit):
            return False, 0.0, f"Monthly quota exhausted for category '{category}'."
        return True, remaining, None

    @staticmethod
    async def get_dashboard_summary(
        db: AsyncSession,
        organization_id: str,
        period_key: str | None = None,
    ) -> dict[str, Any]:
        """Return real aggregated usage metrics across all categories for the dashboard."""
        period = period_key or current_period_key()
        aggs = (
            (
                await db.execute(
                    select(UsageAggregate).where(
                        UsageAggregate.organization_id == organization_id,
                        UsageAggregate.period_key == period,
                    )
                )
            )
            .scalars()
            .all()
        )
        sub = (
            await db.execute(
                select(Subscription).where(Subscription.organization_id == organization_id)
            )
        ).scalar_one_or_none()

        by_category: dict[str, dict[str, Any]] = {}
        for cat in UsageCategory:
            by_category[cat.value] = {
                "category": cat.value,
                "total_quantity": 0.0,
                "total_requests": 0,
                "failed_requests": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_characters": 0,
                "total_duration_seconds": 0.0,
                "quota": sub.category_quotas.get(cat.value) if sub else None,
            }

        for row in aggs:
            bucket = by_category.setdefault(
                row.category,
                {
                    "category": row.category,
                    "total_quantity": 0.0,
                    "total_requests": 0,
                    "failed_requests": 0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "total_characters": 0,
                    "total_duration_seconds": 0.0,
                    "quota": sub.category_quotas.get(row.category) if sub else None,
                },
            )
            bucket["total_quantity"] += row.total_quantity
            bucket["total_requests"] += row.total_requests
            bucket["failed_requests"] += row.failed_requests
            bucket["total_input_tokens"] += row.total_input_tokens
            bucket["total_output_tokens"] += row.total_output_tokens
            bucket["total_characters"] += row.total_characters
            bucket["total_duration_seconds"] += row.total_duration_seconds

        for bucket in by_category.values():
            q = bucket["quota"]
            bucket["remaining"] = (
                max(0.0, float(q) - bucket["total_quantity"]) if q is not None else None
            )

        return {
            "period_key": period,
            "categories": list(by_category.values()),
        }
