"""Centralized security configuration using Pydantic Settings."""

import os
import secrets

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SecuritySettings(BaseSettings):
    """JWT, password, encryption, cookie, CORS, TURN, and SSRF controls."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    encryption_key: str = ""
    cookie_secure: bool = False
    cookie_samesite: str = "lax"
    rate_limit_requests_per_minute: int = 120
    tool_http_allowed_domains: str = ""
    tool_execution_timeout_seconds: float = 10.0
    allow_private_network_tools: bool = False
    turn_shared_secret: str = ""
    turn_urls: str = ""
    turn_ttl_seconds: int = 3600

    @model_validator(mode="after")
    def _validate_keys(self) -> "SecuritySettings":
        env = os.getenv("ENVIRONMENT", "development").strip().lower()
        if env in {"production", "prod"}:
            if not self.jwt_secret_key.strip():
                raise RuntimeError("JWT_SECRET_KEY must be set in production.")
            if not self.encryption_key.strip():
                raise RuntimeError("ENCRYPTION_KEY must be set in production.")
        if not self.jwt_secret_key.strip():
            self.jwt_secret_key = secrets.token_urlsafe(48)
        if not self.encryption_key.strip():
            self.encryption_key = secrets.token_urlsafe(32)
        return self

    @property
    def allowed_tool_domains(self) -> list[str]:
        """Return normalized domain allowlist for outbound REST API tools."""
        return [d.strip().lower() for d in self.tool_http_allowed_domains.split(",") if d.strip()]
