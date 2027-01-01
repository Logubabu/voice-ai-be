"""TTS providers: Piper (default OSS), optional ElevenLabs and OpenAI."""

import asyncio
import shutil
from pathlib import Path

import httpx

from app.core.config import get_settings
from app.core.constants import TTSProviderName
from app.core.provider_config import ProviderConfigurationError
from app.providers.base import ProviderHealth, TTSProvider


class PiperTTSProvider(TTSProvider):
    """Local open-source Piper neural TTS adapter."""

    name = TTSProviderName.PIPER
    is_paid = False

    def __init__(self, binary_path: str, model_path: str) -> None:
        self.binary_path = binary_path
        self.model_path = model_path

    async def synthesize(
        self, text: str, *, voice_id: str = "default", speed: float = 1.0
    ) -> bytes:
        import importlib.util
        import io
        import wave

        model = voice_id if (voice_id != "default" and Path(voice_id).exists()) else self.model_path
        if not model or not Path(model).exists():
            raise ProviderConfigurationError(
                "PIPER_MODEL_PATH must point to a valid Piper .onnx voice model."
            )

        if importlib.util.find_spec("piper") is not None:
            from piper.voice import PiperVoice  # type: ignore[import-not-found]

            voice = PiperVoice.load(model)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize_wav(text, wf)
            return buf.getvalue()

        exe = shutil.which(self.binary_path)
        if not exe:
            raise ProviderConfigurationError(
                f"Piper binary '{self.binary_path}' not found and piper-tts not installed."
            )
        length_scale = max(0.5, min(2.0, 1.0 / max(speed, 0.5)))
        proc = await asyncio.create_subprocess_exec(
            exe,
            "--model",
            model,
            "--length_scale",
            f"{length_scale:.2f}",
            "--output_file",
            "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(text.encode("utf-8")), timeout=20.0
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Piper TTS failed: {stderr.decode('utf-8', errors='ignore')[:200]}")
        return stdout

    async def health_check(self) -> ProviderHealth:
        import importlib.util

        py_ok = importlib.util.find_spec("piper") is not None
        exe = shutil.which(self.binary_path)
        model_ok = bool(self.model_path and Path(self.model_path).exists())
        healthy = bool((py_ok or exe) and model_ok)
        if not (py_ok or exe):
            msg = f"Piper binary '{self.binary_path}' not installed."
        elif not model_ok:
            msg = "Piper ready, PIPER_MODEL_PATH not configured."
        else:
            msg = "Piper TTS ready."
        return ProviderHealth(
            name=self.name,
            category="tts",
            enabled=True,
            healthy=healthy,
            is_paid=False,
            message=msg,
        )


class OptionalExternalTTSProvider(TTSProvider):
    """Optional paid TTS provider adapter (disabled by default)."""

    is_paid = True

    def __init__(self, name: str, enabled: bool, api_key: str) -> None:
        self.name = name
        self.enabled = enabled
        self.api_key = api_key

    async def synthesize(
        self, text: str, *, voice_id: str = "default", speed: float = 1.0
    ) -> bytes:
        if not self.enabled:
            raise ProviderConfigurationError(f"TTS provider '{self.name}' is disabled.")
        if not self.api_key:
            raise ProviderConfigurationError(f"TTS provider '{self.name}' requires an API key.")
        if self.name == TTSProviderName.ELEVENLABS:
            target_voice = voice_id if voice_id != "default" else "21m00Tcm4TlvDq8ikWAM"
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{target_voice}"
            headers = {"xi-api-key": self.api_key, "Content-Type": "application/json"}
            payload = {
                "text": text,
                "model_id": "eleven_turbo_v2_5",
                "voice_settings": {"speed": speed},
            }
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.content
        if self.name == TTSProviderName.OPENAI:
            target_voice = voice_id if voice_id != "default" else "alloy"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            openai_payload: dict[str, object] = {
                "model": "tts-1",
                "input": text,
                "voice": target_voice,
                "speed": speed,
            }
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/audio/speech", headers=headers, json=openai_payload
                )
                resp.raise_for_status()
                return resp.content
        if self.name == TTSProviderName.SARVAM:
            cfg = get_settings().providers
            headers = {"api-subscription-key": self.api_key, "Content-Type": "application/json"}
            target_voice = cfg.sarvam_tts_voice if voice_id == "default" else voice_id
            sarvam_payload: dict[str, object] = {
                "inputs": [text],
                "target_language_code": "en-IN",
                "speaker": target_voice,
                "model": cfg.sarvam_tts_model,
            }
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.sarvam.ai/text-to-speech", headers=headers, json=sarvam_payload
                )
                resp.raise_for_status()
                audios = resp.json().get("audios", [])
                if not audios:
                    raise RuntimeError("Sarvam TTS returned empty audio.")
                import base64

                return base64.b64decode(str(audios[0]))
        if self.name == TTSProviderName.CARTESIA:
            headers = {
                "X-API-Key": self.api_key,
                "Cartesia-Version": "2024-06-10",
                "Content-Type": "application/json",
            }
            cartesia_payload: dict[str, object] = {
                "model_id": "sonic-english",
                "transcript": text,
                "voice": {
                    "mode": "id",
                    "id": (
                        voice_id
                        if voice_id != "default"
                        else "a0e99841-438c-4a64-b679-ae501e7d6091"
                    ),
                },
                "output_format": {
                    "container": "wav",
                    "encoding": "pcm_s16le",
                    "sample_rate": 16000,
                },
            }
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.cartesia.ai/tts/bytes", headers=headers, json=cartesia_payload
                )
                resp.raise_for_status()
                return resp.content
        raise ProviderConfigurationError(f"Unsupported TTS provider: {self.name}")

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            name=self.name,
            category="tts",
            enabled=self.enabled,
            healthy=bool(self.enabled and self.api_key),
            is_paid=True,
            message=(
                "Configured and ready."
                if (self.enabled and self.api_key)
                else ("Disabled by configuration." if not self.enabled else "API key missing.")
            ),
        )


class OmniVoiceTTSProvider(TTSProvider):
    """Multilingual open-source Omni Voice TTS adapter (HTTP streaming/synthesis)."""

    name = TTSProviderName.OMNI_VOICE
    is_paid = False

    def __init__(self, server_url: str, default_voice: str = "mithra-omni-en") -> None:
        self.server_url = server_url.rstrip("/")
        self.default_voice = default_voice

    async def synthesize(
        self, text: str, *, voice_id: str = "default", speed: float = 1.0
    ) -> bytes:
        if not self.server_url:
            raise ProviderConfigurationError("OMNI_VOICE_URL is not configured.")
        target_voice = self.default_voice if voice_id == "default" else voice_id
        payload = {"text": text, "voice": target_voice, "speed": speed}
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(f"{self.server_url}/synthesize", json=payload)
            resp.raise_for_status()
            return resp.content

    async def health_check(self) -> ProviderHealth:
        if not self.server_url:
            return ProviderHealth(
                name=self.name,
                category="tts",
                enabled=False,
                healthy=False,
                is_paid=False,
                message="OMNI_VOICE_URL not set.",
            )
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.server_url}/health")
                ok = resp.status_code < 500
            return ProviderHealth(
                name=self.name,
                category="tts",
                enabled=True,
                healthy=ok,
                is_paid=False,
                message="Omni Voice reachable." if ok else "Omni Voice returned error.",
                details={"default_voice": self.default_voice},
            )
        except Exception as exc:
            return ProviderHealth(
                name=self.name,
                category="tts",
                enabled=True,
                healthy=False,
                is_paid=False,
                message=f"Omni Voice unreachable: {type(exc).__name__}",
            )


class OpenSourceHttpTTSProvider(TTSProvider):
    """Self-hosted open-source TTS HTTP adapter."""

    is_paid = False

    def __init__(
        self, name: str, server_url: str, env_var: str, local_pkg: str | None = None
    ) -> None:
        self.name = name
        self.server_url = server_url.rstrip("/")
        self.env_var = env_var
        self.local_pkg = local_pkg

    async def synthesize(
        self, text: str, *, voice_id: str = "default", speed: float = 1.0
    ) -> bytes:
        if not self.server_url:
            raise ProviderConfigurationError(f"{self.env_var} is not configured.")
        payload = {"text": text, "voice": voice_id, "speed": speed}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{self.server_url}/synthesize", json=payload)
            resp.raise_for_status()
            return resp.content

    async def health_check(self) -> ProviderHealth:
        import importlib.util

        if self.server_url:
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(f"{self.server_url}/health")
                    ok = resp.status_code < 500
                return ProviderHealth(
                    name=self.name,
                    category="tts",
                    enabled=True,
                    healthy=ok,
                    is_paid=False,
                    message=f"{self.name} reachable." if ok else f"{self.name} returned error.",
                )
            except Exception as exc:
                return ProviderHealth(
                    name=self.name,
                    category="tts",
                    enabled=True,
                    healthy=False,
                    is_paid=False,
                    message=f"{self.name} unreachable: {type(exc).__name__}",
                )
        pkg_ok = bool(self.local_pkg and importlib.util.find_spec(self.local_pkg) is not None)
        return ProviderHealth(
            name=self.name,
            category="tts",
            enabled=pkg_ok,
            healthy=pkg_ok,
            is_paid=False,
            message=(
                f"{self.name} local package ready."
                if pkg_ok
                else f"{self.env_var} not set (optional)."
            ),
        )


def build_tts_provider(name: str | None = None) -> TTSProvider:
    """Resolve a TTS provider strictly enforcing disabled flags."""
    cfg = get_settings().providers
    target = (name or cfg.tts_provider).lower()
    if target == TTSProviderName.PIPER:
        return PiperTTSProvider(cfg.piper_binary_path, cfg.piper_model_path)
    if target == TTSProviderName.OMNI_VOICE:
        return OmniVoiceTTSProvider(cfg.omni_voice_url, cfg.omni_voice_default_voice)
    oss_http_map: dict[str, tuple[str, str, str | None]] = {
        TTSProviderName.QWEN3_TTS: (cfg.qwen3_tts_url, "QWEN3_TTS_URL", None),
        TTSProviderName.CHATTERBOX: (cfg.chatterbox_url, "CHATTERBOX_URL", "chatterbox"),
        TTSProviderName.KOKORO_82M: (cfg.kokoro_82m_url, "KOKORO_82M_URL", "kokoro"),
        TTSProviderName.COSYVOICE_3: (cfg.cosyvoice_3_url, "COSYVOICE_3_URL", None),
        TTSProviderName.POCKET_TTS: (cfg.pocket_tts_url, "POCKET_TTS_URL", "pocket_tts"),
        TTSProviderName.FS_TTS: (cfg.fs_tts_url, "FS_TTS_URL", None),
    }
    if target in oss_http_map:
        url, env_var, local_pkg = oss_http_map[target]
        return OpenSourceHttpTTSProvider(target, url, env_var, local_pkg)
    if target == TTSProviderName.ELEVENLABS:
        return OptionalExternalTTSProvider(
            TTSProviderName.ELEVENLABS, cfg.elevenlabs_enabled, cfg.elevenlabs_api_key
        )
    if target == TTSProviderName.OPENAI:
        return OptionalExternalTTSProvider(
            TTSProviderName.OPENAI, cfg.openai_enabled, cfg.openai_api_key
        )
    if target == TTSProviderName.SARVAM:
        return OptionalExternalTTSProvider(
            TTSProviderName.SARVAM, cfg.sarvam_enabled, cfg.sarvam_api_key
        )
    if target == TTSProviderName.CARTESIA:
        return OptionalExternalTTSProvider(
            TTSProviderName.CARTESIA, cfg.cartesia_enabled, cfg.cartesia_api_key
        )
    raise ProviderConfigurationError(f"Unsupported TTS provider: {target}")
