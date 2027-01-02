"""Provider circuit breaker, health tracking, and ordered failover utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class ProviderCircuitState:
    category: str
    provider: str
    total_attempts: int = 0
    total_successes: int = 0
    total_failures: int = 0
    consecutive_failures: int = 0
    opened_at: float | None = None
    last_error: str | None = None
    last_latency_ms: float | None = None


class CircuitBreakerRegistry:
    """In-memory per-provider circuit breaker & uptime tracker."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._states: dict[tuple[str, str], ProviderCircuitState] = {}

    def _get(self, category: str, provider: str) -> ProviderCircuitState:
        key = (category, provider)
        if key not in self._states:
            self._states[key] = ProviderCircuitState(category=category, provider=provider)
        return self._states[key]

    def circuit_status(self, category: str, provider: str) -> str:
        st = self._get(category, provider)
        if st.opened_at is None:
            return "closed"
        if time.monotonic() - st.opened_at >= self.cooldown_seconds:
            return "half_open"
        return "open"

    def is_available(self, category: str, provider: str) -> bool:
        return self.circuit_status(category, provider) != "open"

    def record_success(self, category: str, provider: str, latency_ms: float | None = None) -> None:
        st = self._get(category, provider)
        st.total_attempts += 1
        st.total_successes += 1
        st.consecutive_failures = 0
        st.opened_at = None
        if latency_ms is not None:
            st.last_latency_ms = round(latency_ms, 2)

    def record_failure(self, category: str, provider: str, error: str) -> None:
        st = self._get(category, provider)
        st.total_attempts += 1
        st.total_failures += 1
        st.consecutive_failures += 1
        st.last_error = error[:300]
        if st.consecutive_failures >= self.failure_threshold:
            st.opened_at = time.monotonic()

    def snapshot(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for (cat, prov), st in sorted(self._states.items()):
            uptime = (
                round((st.total_successes / st.total_attempts) * 100.0, 2)
                if st.total_attempts > 0
                else 100.0
            )
            rows.append(
                {
                    "category": cat,
                    "provider": prov,
                    "circuit_state": self.circuit_status(cat, prov),
                    "uptime_pct": uptime,
                    "total_attempts": st.total_attempts,
                    "total_successes": st.total_successes,
                    "total_failures": st.total_failures,
                    "consecutive_failures": st.consecutive_failures,
                    "last_latency_ms": st.last_latency_ms,
                    "last_error": st.last_error,
                }
            )
        return rows

    def reset(self) -> None:
        self._states.clear()


def ordered_provider_chain(primary: str, fallbacks: list[str] | None = None) -> list[str]:
    """Build a deduplicated ordered provider list starting with primary."""
    chain: list[str] = []
    for name in [primary, *(fallbacks or [])]:
        cleaned = str(name).strip()
        if cleaned and cleaned not in chain:
            chain.append(cleaned)
    return chain


circuit_breakers = CircuitBreakerRegistry()
