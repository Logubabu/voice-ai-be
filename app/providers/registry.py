"""Centralized provider registry and health check aggregator."""

import asyncio

from app.core.config import get_settings
from app.core.constants import (
    LLMProviderName,
    SearchProviderName,
    STTProviderName,
    TTSProviderName,
)
from app.providers.base import ProviderHealth
from app.providers.embeddings.providers import build_embedding_provider
from app.providers.llm.providers import build_llm_provider
from app.providers.search.providers import build_search_provider
from app.providers.stt.providers import build_stt_provider
from app.providers.tts.providers import build_tts_provider


async def collect_provider_health() -> list[dict[str, object]]:
    """Run non-blocking health checks across all configured providers."""
    checks = [
        build_llm_provider(LLMProviderName.OLLAMA).health_check(),
        build_llm_provider(LLMProviderName.OPENAI).health_check(),
        build_llm_provider(LLMProviderName.GEMINI).health_check(),
        build_llm_provider(LLMProviderName.GROQ).health_check(),
        build_llm_provider(LLMProviderName.CEREBRAS).health_check(),
        build_llm_provider(LLMProviderName.HUGGINGFACE).health_check(),
        build_llm_provider(LLMProviderName.OPENROUTER).health_check(),
        build_stt_provider(STTProviderName.FASTER_WHISPER).health_check(),
        build_stt_provider(STTProviderName.TINY_ASR).health_check(),
        build_stt_provider(STTProviderName.WHISPER_CPP).health_check(),
        build_stt_provider(STTProviderName.SHERPA_ONNX).health_check(),
        build_stt_provider(STTProviderName.VOSK).health_check(),
        build_stt_provider(STTProviderName.MOONSHINE).health_check(),
        build_stt_provider(STTProviderName.QWEN3_ASR).health_check(),
        build_stt_provider(STTProviderName.DEEPGRAM).health_check(),
        build_stt_provider(STTProviderName.SARVAM).health_check(),
        build_stt_provider(STTProviderName.GROQ).health_check(),
        build_tts_provider(TTSProviderName.PIPER).health_check(),
        build_tts_provider(TTSProviderName.OMNI_VOICE).health_check(),
        build_tts_provider(TTSProviderName.QWEN3_TTS).health_check(),
        build_tts_provider(TTSProviderName.CHATTERBOX).health_check(),
        build_tts_provider(TTSProviderName.KOKORO_82M).health_check(),
        build_tts_provider(TTSProviderName.COSYVOICE_3).health_check(),
        build_tts_provider(TTSProviderName.POCKET_TTS).health_check(),
        build_tts_provider(TTSProviderName.FS_TTS).health_check(),
        build_tts_provider(TTSProviderName.ELEVENLABS).health_check(),
        build_tts_provider(TTSProviderName.SARVAM).health_check(),
        build_tts_provider(TTSProviderName.CARTESIA).health_check(),
        build_search_provider(SearchProviderName.SEARXNG).health_check(),
        build_embedding_provider().health_check(),
    ]
    results: list[ProviderHealth] = await asyncio.gather(*checks)
    cfg = get_settings().providers
    nc_providers = [
        {
            "name": nc_name,
            "category": "noise_cancellation",
            "enabled": bool(
                cfg.noise_cancellation_enabled and cfg.noise_cancellation_provider == nc_name
            ),
            "healthy": cfg.noise_cancellation_enabled,
            "is_paid": False,
            "message": (
                f"Active noise cancellation ({nc_name})."
                if cfg.noise_cancellation_provider == nc_name
                else f"Available noise cancellation ({nc_name})."
            ),
            "details": {"sample_rate": cfg.audio_input_sample_rate},
        }
        for nc_name in ("rnnoise", "webrtc_ns", "deepfilternet", "passthrough")
    ]
    return [
        {
            "name": r.name,
            "category": r.category,
            "enabled": r.enabled,
            "healthy": r.healthy,
            "is_paid": r.is_paid,
            "message": r.message,
            "details": r.details,
        }
        for r in results
    ] + nc_providers
