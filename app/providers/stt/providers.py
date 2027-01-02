"""STT providers: faster-whisper (default OSS), whisper.cpp, optional OpenAI/Deepgram."""

import asyncio
import importlib.util
import io
import tempfile
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.core.config import get_settings
from app.core.constants import STTProviderName
from app.core.provider_config import ProviderConfigurationError
from app.providers.base import ProviderHealth, STTProvider

_WHISPER_MODEL_CACHE: dict[str, object] = {}


def _get_cached_whisper_model(model_size: str) -> object:
    """Load and cache WhisperModel in memory so turns never reload or hit HF on every request."""
    cached = _WHISPER_MODEL_CACHE.get(model_size)
    if cached is not None:
        return cached
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8", local_files_only=True)
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
    _WHISPER_MODEL_CACHE[model_size] = model
    return model


def _decode_audio_for_whisper(audio_bytes: bytes) -> Any:
    """Decode WAV bytes directly to 16kHz mono float32 ndarray to avoid PyAV metadata_errors."""
    if audio_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            pcm = wf.readframes(wf.getnframes())
        if sw == 2 and pcm:
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1)
            if sr != 16000 and len(arr) > 1:
                target_len = max(1, int(len(arr) * 16000 / sr))
                arr = np.interp(
                    np.linspace(0, len(arr) - 1, target_len),
                    np.arange(len(arr)),
                    arr,
                ).astype(np.float32)
            return arr
    return io.BytesIO(audio_bytes)


class FasterWhisperSTTProvider(STTProvider):
    """Local open-source faster-whisper STT adapter."""

    name = STTProviderName.FASTER_WHISPER
    is_paid = False

    def __init__(self, model_size: str) -> None:
        self.model_size = model_size
        self._model: object | None = None

    def _load_model(self) -> object:
        if self._model is None:
            self._model = _get_cached_whisper_model(self.model_size)
        return self._model

    async def transcribe(self, audio_bytes: bytes, *, language: str = "en") -> str:
        if importlib.util.find_spec("faster_whisper") is None:
            raise ProviderConfigurationError(
                "faster-whisper is not installed. Install optional voice dependencies."
            )

        def _run_sync() -> str:
            model = self._load_model()
            audio_input = _decode_audio_for_whisper(audio_bytes)
            segments, _info = model.transcribe(  # type: ignore[attr-defined]
                audio_input, language=language.split("-")[0]
            )
            return " ".join(seg.text.strip() for seg in segments).strip()

        return await asyncio.to_thread(_run_sync)

    async def health_check(self) -> ProviderHealth:
        installed = importlib.util.find_spec("faster_whisper") is not None
        return ProviderHealth(
            name=self.name,
            category="stt",
            enabled=True,
            healthy=installed,
            is_paid=False,
            message=(
                f"faster-whisper ready (model={self.model_size})."
                if installed
                else "faster-whisper package not installed in lightweight core runtime."
            ),
            details={"model": self.model_size},
        )


class WhisperCppSTTProvider(STTProvider):
    """Self-hosted whisper.cpp HTTP server STT adapter."""

    name = STTProviderName.WHISPER_CPP
    is_paid = False

    def __init__(self, server_url: str) -> None:
        self.server_url = server_url.rstrip("/")

    async def transcribe(self, audio_bytes: bytes, *, language: str = "en") -> str:
        if not self.server_url:
            raise ProviderConfigurationError("WHISPER_CPP_URL is not configured.")
        files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
        data = {"language": language.split("-")[0]}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{self.server_url}/inference", files=files, data=data)
            resp.raise_for_status()
            return str(resp.json().get("text", "")).strip()

    async def health_check(self) -> ProviderHealth:
        if not self.server_url:
            return ProviderHealth(
                name=self.name,
                category="stt",
                enabled=False,
                healthy=False,
                is_paid=False,
                message="WHISPER_CPP_URL not set.",
            )
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(self.server_url)
                ok = resp.status_code < 500
            return ProviderHealth(
                name=self.name,
                category="stt",
                enabled=True,
                healthy=ok,
                is_paid=False,
                message="whisper.cpp reachable." if ok else "whisper.cpp returned error.",
            )
        except Exception as exc:
            return ProviderHealth(
                name=self.name,
                category="stt",
                enabled=True,
                healthy=False,
                is_paid=False,
                message=f"whisper.cpp unreachable: {type(exc).__name__}",
            )


class OptionalExternalSTTProvider(STTProvider):
    """Optional paid STT provider adapter (strictly gated by enabled flag)."""

    is_paid = True

    def __init__(self, name: str, enabled: bool, api_key: str) -> None:
        self.name = name
        self.enabled = enabled
        self.api_key = api_key

    async def transcribe(self, audio_bytes: bytes, *, language: str = "en") -> str:
        if not self.enabled:
            raise ProviderConfigurationError(f"STT provider '{self.name}' is disabled.")
        if not self.api_key:
            raise ProviderConfigurationError(f"STT provider '{self.name}' requires an API key.")
        if self.name == STTProviderName.OPENAI:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
            data = {"model": "whisper-1", "language": language.split("-")[0]}
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers=headers,
                    files=files,
                    data=data,
                )
                resp.raise_for_status()
                return str(resp.json().get("text", "")).strip()
        if self.name == STTProviderName.DEEPGRAM:
            headers = {"Authorization": f"Token {self.api_key}", "Content-Type": "audio/wav"}
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.deepgram.com/v1/listen",
                    headers=headers,
                    params={"model": "nova-2", "language": language.split("-")[0]},
                    content=audio_bytes,
                )
                resp.raise_for_status()
                channels = resp.json().get("results", {}).get("channels", [{}])
                return str(channels[0].get("alternatives", [{}])[0].get("transcript", "")).strip()
        if self.name == STTProviderName.GROQ:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
            data = {"model": "whisper-large-v3-turbo", "language": language.split("-")[0]}
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers=headers,
                    files=files,
                    data=data,
                )
                resp.raise_for_status()
                return str(resp.json().get("text", "")).strip()
        if self.name == STTProviderName.SARVAM:
            cfg = get_settings().providers
            headers = {"api-subscription-key": self.api_key}
            files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
            data = {"model": cfg.sarvam_model, "language_code": language}
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers=headers,
                    files=files,
                    data=data,
                )
                resp.raise_for_status()
                return str(resp.json().get("transcript", "")).strip()
        raise ProviderConfigurationError(f"Unsupported STT provider: {self.name}")

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            name=self.name,
            category="stt",
            enabled=self.enabled,
            healthy=bool(self.enabled and self.api_key),
            is_paid=True,
            message=(
                "Configured and ready."
                if (self.enabled and self.api_key)
                else ("Disabled by configuration." if not self.enabled else "API key missing.")
            ),
            details={"binary_check": Path(".").name},
        )


class TinyASRSTTProvider(STTProvider):
    """Low-latency open-source Tiny ASR STT adapter (HTTP server or local tiny int8 model)."""

    name = STTProviderName.TINY_ASR
    is_paid = False

    def __init__(self, server_url: str, model_size: str = "tiny.en") -> None:
        self.server_url = server_url.rstrip("/")
        self.model_size = model_size
        self._model: Any = None

    async def transcribe(self, audio_bytes: bytes, *, language: str = "en") -> str:
        if self.server_url:
            files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
            data = {"language": language.split("-")[0], "model": self.model_size}
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(f"{self.server_url}/transcribe", files=files, data=data)
                resp.raise_for_status()
                return str(resp.json().get("text", "")).strip()
        if importlib.util.find_spec("faster_whisper") is None:
            raise ProviderConfigurationError(
                "Tiny ASR requires TINY_ASR_URL or faster-whisper installed."
            )

        def _run_sync() -> str:
            if self._model is None:
                self._model = _get_cached_whisper_model(self.model_size)
            audio_input = _decode_audio_for_whisper(audio_bytes)
            segments, _info = self._model.transcribe(  # type: ignore[attr-defined]
                audio_input, language=language.split("-")[0], beam_size=1
            )
            return " ".join(seg.text.strip() for seg in segments).strip()

        return await asyncio.to_thread(_run_sync)

    async def health_check(self) -> ProviderHealth:
        if self.server_url:
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(f"{self.server_url}/health")
                    ok = resp.status_code < 500
                return ProviderHealth(
                    name=self.name,
                    category="stt",
                    enabled=True,
                    healthy=ok,
                    is_paid=False,
                    message="Tiny ASR server reachable." if ok else "Tiny ASR server error.",
                    details={"model": self.model_size},
                )
            except Exception as exc:
                return ProviderHealth(
                    name=self.name,
                    category="stt",
                    enabled=True,
                    healthy=False,
                    is_paid=False,
                    message=f"Tiny ASR unreachable: {type(exc).__name__}",
                )
        installed = importlib.util.find_spec("faster_whisper") is not None
        return ProviderHealth(
            name=self.name,
            category="stt",
            enabled=installed,
            healthy=installed,
            is_paid=False,
            message=(
                f"Tiny ASR local ready (model={self.model_size})."
                if installed
                else "TINY_ASR_URL not set and faster-whisper not installed."
            ),
            details={"model": self.model_size},
        )


class SherpaOnnxSTTProvider(STTProvider):
    """Local open-source Sherpa-ONNX offline/streaming STT adapter."""

    name = STTProviderName.SHERPA_ONNX
    is_paid = False

    def __init__(self, model_dir: str = "") -> None:
        self.model_dir = model_dir

    async def transcribe(self, audio_bytes: bytes, *, language: str = "en") -> str:
        _ = language
        if importlib.util.find_spec("sherpa_onnx") is None:
            raise ProviderConfigurationError("sherpa-onnx package is not installed.")
        model_path = Path(self.model_dir)
        if not self.model_dir or not model_path.exists():
            raise ProviderConfigurationError(
                "SHERPA_ONNX_MODEL_DIR must point to a valid sherpa-onnx model directory."
            )
        tokens = model_path / "tokens.txt"
        encoder = next(model_path.glob("encoder-*.onnx"), None)
        decoder = next(model_path.glob("decoder-*.onnx"), None)
        joiner = next(model_path.glob("joiner-*.onnx"), None)
        if not (tokens.exists() and encoder and decoder and joiner):
            raise ProviderConfigurationError(
                "Sherpa-ONNX requires tokens.txt, encoder-*.onnx, decoder-*.onnx, joiner-*.onnx."
            )
        import wave

        import numpy as np
        import sherpa_onnx  # type: ignore[import-not-found]

        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=2,
            sample_rate=16000,
            feature_dim=80,
        )
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        stream = recognizer.create_stream()
        stream.accept_waveform(sr, samples)
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return str(recognizer.get_result(stream)).strip()

    async def health_check(self) -> ProviderHealth:
        installed = importlib.util.find_spec("sherpa_onnx") is not None
        model_ok = bool(self.model_dir and Path(self.model_dir).exists())
        return ProviderHealth(
            name=self.name,
            category="stt",
            enabled=installed,
            healthy=bool(installed and model_ok),
            is_paid=False,
            message=(
                "Sherpa-ONNX ready."
                if (installed and model_ok)
                else (
                    "sherpa-onnx installed; set SHERPA_ONNX_MODEL_DIR to enable."
                    if installed
                    else "sherpa-onnx package not installed."
                )
            ),
        )


class VoskSTTProvider(STTProvider):
    """Local open-source Vosk offline STT adapter."""

    name = STTProviderName.VOSK
    is_paid = False

    def __init__(self, model_path: str = "") -> None:
        self.model_path = model_path

    async def transcribe(self, audio_bytes: bytes, *, language: str = "en") -> str:
        _ = language
        if importlib.util.find_spec("vosk") is None:
            raise ProviderConfigurationError("vosk package is not installed.")
        if not self.model_path or not Path(self.model_path).exists():
            raise ProviderConfigurationError("VOSK_MODEL_PATH must point to a valid Vosk model.")
        import json
        import wave

        from vosk import KaldiRecognizer, Model  # type: ignore[import-not-found]

        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            rec = KaldiRecognizer(Model(self.model_path), wf.getframerate())
            while True:
                data = wf.readframes(4000)
                if not data:
                    break
                rec.AcceptWaveform(data)
            return str(json.loads(rec.FinalResult()).get("text", "")).strip()

    async def health_check(self) -> ProviderHealth:
        installed = importlib.util.find_spec("vosk") is not None
        model_ok = bool(self.model_path and Path(self.model_path).exists())
        return ProviderHealth(
            name=self.name,
            category="stt",
            enabled=installed,
            healthy=bool(installed and model_ok),
            is_paid=False,
            message=(
                "Vosk STT ready."
                if (installed and model_ok)
                else (
                    "vosk installed; set VOSK_MODEL_PATH to enable."
                    if installed
                    else "vosk package not installed."
                )
            ),
        )


class MoonshineSTTProvider(STTProvider):
    """Local open-source UsefulSensors Moonshine ONNX STT adapter."""

    name = STTProviderName.MOONSHINE
    is_paid = False

    def __init__(self, model_name: str = "moonshine/tiny") -> None:
        self.model_name = model_name

    async def transcribe(self, audio_bytes: bytes, *, language: str = "en") -> str:
        _ = language
        if importlib.util.find_spec("moonshine_onnx") is None:
            raise ProviderConfigurationError("moonshine-onnx package is not installed.")
        import moonshine_onnx  # type: ignore[import-not-found]

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            result = moonshine_onnx.transcribe(tmp.name, self.model_name)
            return " ".join(result).strip() if isinstance(result, list) else str(result).strip()

    async def health_check(self) -> ProviderHealth:
        installed = importlib.util.find_spec("moonshine_onnx") is not None
        return ProviderHealth(
            name=self.name,
            category="stt",
            enabled=installed,
            healthy=installed,
            is_paid=False,
            message=(
                f"Moonshine ready (model={self.model_name})."
                if installed
                else "moonshine-onnx not installed (optional)."
            ),
            details={"model": self.model_name},
        )


class Qwen3ASRSTTProvider(STTProvider):
    """Open-source Qwen3-ASR HTTP inference adapter (vLLM / OpenAI-compatible audio endpoint)."""

    name = STTProviderName.QWEN3_ASR
    is_paid = False

    def __init__(self, server_url: str = "", model: str = "Qwen/Qwen3-ASR-1.7B") -> None:
        self.server_url = server_url.rstrip("/")
        self.model = model

    async def transcribe(self, audio_bytes: bytes, *, language: str = "en") -> str:
        if not self.server_url:
            raise ProviderConfigurationError("QWEN3_ASR_URL is not configured.")
        files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
        data = {"model": self.model, "language": language.split("-")[0]}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.server_url}/v1/audio/transcriptions", files=files, data=data
            )
            resp.raise_for_status()
            return str(resp.json().get("text", "")).strip()

    async def health_check(self) -> ProviderHealth:
        if not self.server_url:
            return ProviderHealth(
                name=self.name,
                category="stt",
                enabled=False,
                healthy=False,
                is_paid=False,
                message="QWEN3_ASR_URL not set (optional).",
            )
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.server_url}/health")
                ok = resp.status_code < 500
            return ProviderHealth(
                name=self.name,
                category="stt",
                enabled=True,
                healthy=ok,
                is_paid=False,
                message="Qwen3-ASR reachable." if ok else "Qwen3-ASR returned error.",
                details={"model": self.model},
            )
        except Exception as exc:
            return ProviderHealth(
                name=self.name,
                category="stt",
                enabled=True,
                healthy=False,
                is_paid=False,
                message=f"Qwen3-ASR unreachable: {type(exc).__name__}",
            )


def build_stt_provider(name: str | None = None) -> STTProvider:
    """Resolve an STT provider strictly enforcing disabled flags."""
    cfg = get_settings().providers
    target = (name or cfg.stt_provider).lower()
    if target == STTProviderName.FASTER_WHISPER:
        return FasterWhisperSTTProvider(cfg.faster_whisper_model)
    if target == STTProviderName.TINY_ASR:
        return TinyASRSTTProvider(cfg.tiny_asr_url, cfg.tiny_asr_model)
    if target == STTProviderName.WHISPER_CPP:
        return WhisperCppSTTProvider(cfg.whisper_cpp_url)
    if target == STTProviderName.SHERPA_ONNX:
        return SherpaOnnxSTTProvider(cfg.sherpa_onnx_model_dir)
    if target == STTProviderName.VOSK:
        return VoskSTTProvider(cfg.vosk_model_path)
    if target == STTProviderName.MOONSHINE:
        return MoonshineSTTProvider(cfg.moonshine_model)
    if target == STTProviderName.QWEN3_ASR:
        return Qwen3ASRSTTProvider(cfg.qwen3_asr_url, cfg.qwen3_asr_model)
    if target == STTProviderName.OPENAI:
        return OptionalExternalSTTProvider(
            STTProviderName.OPENAI, cfg.openai_enabled, cfg.openai_api_key
        )
    if target == STTProviderName.DEEPGRAM:
        return OptionalExternalSTTProvider(
            STTProviderName.DEEPGRAM, cfg.deepgram_enabled, cfg.deepgram_api_key
        )
    if target == STTProviderName.SARVAM:
        return OptionalExternalSTTProvider(
            STTProviderName.SARVAM, cfg.sarvam_enabled, cfg.sarvam_api_key
        )
    if target == STTProviderName.GROQ:
        return OptionalExternalSTTProvider(STTProviderName.GROQ, cfg.groq_enabled, cfg.groq_api_key)
    raise ProviderConfigurationError(f"Unsupported STT provider: {target}")
