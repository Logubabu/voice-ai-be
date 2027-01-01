"""Optional telephony adapter boundary (FreeSWITCH ESL/WS, Twilio, Plivo, Vonage)."""

import base64
import hashlib
import hmac
from dataclasses import dataclass

from app.core.config import get_settings


@dataclass(slots=True)
class TelephonyAdapterInfo:
    """Metadata describing an optional PSTN / SIP telephony connector."""

    provider: str
    is_open_source: bool
    configured: bool
    notes: str


def verify_twilio_signature(
    url: str, params: dict[str, str], signature: str, auth_token: str
) -> bool:
    """Validate X-Twilio-Signature HMAC-SHA1 webhook signature."""
    if not auth_token or not signature:
        return False
    payload = url + "".join(f"{k}{params[k]}" for k in sorted(params.keys()))
    digest = hmac.new(auth_token.encode("utf-8"), payload.encode("utf-8"), hashlib.sha1).digest()
    expected = base64.b64encode(digest).decode("utf-8")
    return hmac.compare_digest(expected, signature)


def list_telephony_adapters() -> list[TelephonyAdapterInfo]:
    """Return available optional telephony adapters with live config status."""
    cfg = get_settings().providers
    return [
        TelephonyAdapterInfo(
            provider="freeswitch",
            is_open_source=True,
            configured=bool(cfg.freeswitch_enabled and cfg.freeswitch_host),
            notes=("Self-hosted SIP/ESL bridge (MPL-1.1). Preserves mod_audio_stream contract."),
        ),
        TelephonyAdapterInfo(
            provider="twilio",
            is_open_source=False,
            configured=bool(
                cfg.twilio_enabled and cfg.twilio_account_sid and cfg.twilio_auth_token
            ),
            notes="Optional external PSTN carrier; disabled by default.",
        ),
        TelephonyAdapterInfo(
            provider="plivo",
            is_open_source=False,
            configured=False,
            notes="Optional external PSTN carrier; disabled by default.",
        ),
        TelephonyAdapterInfo(
            provider="vonage",
            is_open_source=False,
            configured=False,
            notes="Optional external PSTN carrier; disabled by default.",
        ),
    ]
