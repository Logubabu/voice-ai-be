"""Lightweight local open-source AI gateway (STT, TTS, and SearXNG-compatible search)."""

from app.providers.stt.providers import build_stt_provider
from app.providers.tts.providers import build_tts_provider
from fastapi import FastAPI, File, Form, Query, Response, UploadFile
from pydantic import BaseModel

local_ai = FastAPI(title="Mithra Local OSS AI Gateway")


class SynthesizeRequest(BaseModel):
    text: str
    voice: str = "default"
    speed: float = 1.0


@local_ai.get("/")
@local_ai.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@local_ai.post("/inference")
@local_ai.post("/transcribe")
@local_ai.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form("en"),
) -> dict[str, str]:
    audio_bytes = await file.read()
    text = await build_stt_provider("faster_whisper").transcribe(audio_bytes, language=language)
    return {"text": text}


@local_ai.post("/synthesize")
async def synthesize_speech(payload: SynthesizeRequest) -> Response:
    audio = await build_tts_provider("piper").synthesize(
        payload.text, voice_id=payload.voice, speed=payload.speed
    )
    return Response(content=audio, media_type="audio/wav")


@local_ai.get("/search")
async def searxng_compatible_search(
    q: str = Query(...),
    format: str = Query("json"),
) -> dict[str, object]:
    _ = format
    from ddgs import DDGS

    results: list[dict[str, str]] = []
    with DDGS() as ddgs:
        for item in ddgs.text(q, max_results=5):
            results.append(
                {
                    "title": str(item.get("title", "")),
                    "url": str(item.get("href", "")),
                    "content": str(item.get("body", "")),
                }
            )
    return {"query": q, "results": results}
