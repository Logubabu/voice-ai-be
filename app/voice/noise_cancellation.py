"""Noise cancellation abstraction adapted from voice_ai_poc (rnnoise, webrtc, passthrough)."""

from dataclasses import dataclass

from app.core.config import get_settings


@dataclass(slots=True)
class NoiseCancellationConfig:
    enabled: bool
    provider: str  # rnnoise | webrtc | passthrough
    sample_rate: int = 16000


def get_noise_cancellation_config() -> NoiseCancellationConfig:
    """Return active noise cancellation configuration from centralized ProviderSettings."""
    cfg = get_settings().providers
    return NoiseCancellationConfig(
        enabled=cfg.noise_cancellation_enabled,
        provider=cfg.noise_cancellation_provider,
        sample_rate=cfg.audio_input_sample_rate,
    )
