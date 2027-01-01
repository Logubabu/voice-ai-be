"""Pipecat SmallWebRTC real-time voice pipeline manager (adapted from voice_ai_poc)."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
import wave
from collections import deque
from typing import Any

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from app.providers.tts.providers import build_tts_provider
from app.voice.pipeline import VoicePipelineRunner

logger = logging.getLogger(__name__)


def apply_aioice_patches() -> None:
    """Patch aioice/asyncio datagram teardown to avoid closed-socket AttributeError."""
    try:
        import aioice.stun  # type: ignore[import-untyped]

        if hasattr(aioice.stun.Transaction, "_Transaction__retry"):
            orig_retry = aioice.stun.Transaction._Transaction__retry

            def safe_retry(self: Any) -> None:
                try:
                    proto = getattr(self, "_Transaction__protocol", None)
                    if proto is not None:
                        transport = getattr(proto, "transport", None)
                        if (
                            transport is None
                            or getattr(transport, "_sock", None) is None
                            or getattr(transport, "_loop", None) is None
                        ):
                            return
                    orig_retry(self)
                except (AttributeError, RuntimeError, OSError):
                    return

            aioice.stun.Transaction._Transaction__retry = safe_retry
    except Exception as exc:
        logger.debug("aioice patch skipped: %s", exc)


def _pcm_to_wav_bytes(pcm: bytes, sample_rate: int, num_channels: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(max(1, num_channels))
        wf.setsampwidth(2)
        wf.setframerate(max(8000, sample_rate))
        wf.writeframes(pcm)
    return buf.getvalue()


class VoiceSessionProcessor(FrameProcessor):
    """Pipecat FrameProcessor bridging SmallWebRTC audio + Silero VAD to VoicePipelineRunner."""

    def __init__(
        self,
        runner: VoicePipelineRunner,
        connection: SmallWebRTCConnection,
        session_id: str,
        vad: SileroVADAnalyzer,
    ) -> None:
        super().__init__()
        self.runner = runner
        self.connection = connection
        self.session_id = session_id
        self._vad = vad
        self._vad_sample_rate_set = False
        self._recording = False
        self._preroll: deque[bytes] = deque(maxlen=10)
        self._pcm_buffer = bytearray()
        self._sample_rate = 16000
        self._num_channels = 1
        self._cancel_event: asyncio.Event | None = None
        self._turn_task: asyncio.Task[None] | None = None
        self._greeting_sent = False

    def _send_dc(self, payload: dict[str, Any]) -> None:
        try:
            self.connection.send_app_message(payload)
        except Exception as exc:
            logger.debug("DataChannel send skipped: %s", exc)

    async def _push_wav_audio(self, wav_bytes: bytes, cancel_event: asyncio.Event) -> None:
        """Decode WAV bytes and stream 20ms TTSAudioRawFrame chunks to WebRTC output."""
        if not wav_bytes or cancel_event.is_set():
            return
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                pcm = wf.readframes(wf.getnframes())
        except Exception as exc:
            logger.warning("Unable to decode WAV for WebRTC playback: %s", exc)
            return

        if sw != 2 or not pcm:
            return

        await self.push_frame(TTSStartedFrame(), FrameDirection.DOWNSTREAM)
        self._send_dc({"type": "state", "state": "speaking"})
        chunk_bytes = max(320, int(sr * ch * 2 * 0.02))  # 20ms frames
        for offset in range(0, len(pcm), chunk_bytes):
            if cancel_event.is_set():
                break
            chunk = pcm[offset : offset + chunk_bytes]
            await self.push_frame(
                TTSAudioRawFrame(audio=chunk, sample_rate=sr, num_channels=ch),
                FrameDirection.DOWNSTREAM,
            )
            await asyncio.sleep(0.015)
        await self.push_frame(TTSStoppedFrame(), FrameDirection.DOWNSTREAM)
        if not cancel_event.is_set():
            self._send_dc({"type": "state", "state": "listening"})

    async def _send_initial_greeting(self) -> None:
        if self._greeting_sent:
            return
        self._greeting_sent = True
        for _ in range(30):
            if self.connection.is_connected():
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.35)

        welcome = (self.runner.config.welcome_message or "").strip()
        if not welcome:
            self._send_dc({"type": "state", "state": "listening"})
            return

        self._send_dc(
            {
                "type": "transcript",
                "sender": "ai",
                "text": welcome,
                "timestamp": time.strftime("%I:%M %p"),
            }
        )
        for tts_name in (self.runner.config.tts_provider, "piper"):
            try:
                tts = build_tts_provider(tts_name)
                wav_bytes = await tts.synthesize(
                    welcome,
                    voice_id=self.runner.config.voice_id,
                    speed=self.runner.config.speech_speed,
                )
                if wav_bytes:
                    await self._push_wav_audio(wav_bytes, asyncio.Event())
                    return
            except Exception as exc:
                logger.debug("WebRTC welcome TTS failed with %s: %s", tts_name, exc)
        self._send_dc({"type": "state", "state": "listening"})

    async def _run_turn(self, wav_bytes: bytes, cancel_event: asyncio.Event) -> None:
        async def emit(event: dict[str, object]) -> None:
            etype = str(event.get("type", ""))
            if etype == "transcript":
                self._send_dc(
                    {
                        "type": "transcript",
                        "sender": "user" if event.get("role") == "user" else "ai",
                        "text": event.get("text", ""),
                        "timestamp": time.strftime("%I:%M %p"),
                    }
                )
            elif etype in {"turn_complete", "assistant_done"}:
                if event.get("text"):
                    self._send_dc(
                        {
                            "type": "transcript",
                            "sender": "ai",
                            "text": event.get("text", ""),
                            "timestamp": time.strftime("%I:%M %p"),
                        }
                    )
                if event.get("latency"):
                    self._send_dc({"type": "latency", "latency": event["latency"]})
            elif etype == "audio" and event.get("data_base64"):
                raw = base64.b64decode(str(event["data_base64"]))
                await self._push_wav_audio(raw, cancel_event)
            elif etype in {"error", "warning"} and event.get("message"):
                self._send_dc({"type": etype, "message": event["message"]})

        try:
            await self.runner.process_turn(
                audio_bytes=wav_bytes,
                emit=emit,
                cancel_event=cancel_event,
            )
        except Exception as exc:
            logger.exception("WebRTC turn processing error: %s", exc)
            self._send_dc({"type": "error", "message": str(exc)})
            self._send_dc({"type": "state", "state": "listening"})

    async def _handle_barge_in(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._send_dc({"type": "interruption"})
        self._send_dc({"type": "state", "state": "listening"})
        await self.push_frame(TTSStoppedFrame(), FrameDirection.DOWNSTREAM)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            asyncio.create_task(self._send_initial_greeting())

        elif isinstance(frame, InputTransportMessageFrame):
            msg = frame.message if isinstance(frame.message, dict) else {}
            if msg.get("type") in {"barge_in", "interrupt"}:
                await self._handle_barge_in()

        elif isinstance(frame, InputAudioRawFrame):
            if frame.audio:
                sr = frame.sample_rate or 16000
                self._sample_rate = sr
                self._num_channels = frame.num_channels or 1
                if not self._vad_sample_rate_set:
                    self._vad.set_sample_rate(sr)
                    self._vad_sample_rate_set = True

                vad_state = await self._vad.analyze_audio(frame.audio)
                if vad_state in (VADState.STARTING, VADState.SPEAKING):
                    if not self._recording:
                        self._recording = True
                        self._pcm_buffer.clear()
                        for pre in self._preroll:
                            self._pcm_buffer.extend(pre)
                        self._preroll.clear()
                        logger.info("[WEBRTC-VAD] Speech started (session=%s)", self.session_id)
                        await self._handle_barge_in()
                    self._pcm_buffer.extend(frame.audio)
                else:
                    if self._recording:
                        self._recording = False
                        captured = bytes(self._pcm_buffer)
                        self._pcm_buffer.clear()
                        logger.info(
                            "[WEBRTC-VAD] Speech stopped (session=%s, bytes=%d)",
                            self.session_id,
                            len(captured),
                        )
                        if len(captured) > 3200:
                            wav_bytes = _pcm_to_wav_bytes(
                                captured,
                                self._sample_rate,
                                self._num_channels,
                            )
                            self._send_dc({"type": "state", "state": "processing"})
                            if self._cancel_event is not None:
                                self._cancel_event.set()
                            self._cancel_event = asyncio.Event()
                            self._turn_task = asyncio.create_task(
                                self._run_turn(wav_bytes, self._cancel_event)
                            )
                    else:
                        self._preroll.append(frame.audio)

        elif isinstance(frame, (EndFrame, CancelFrame)) and self._cancel_event is not None:
            self._cancel_event.set()

        await self.push_frame(frame, direction)


class WebRTCManager:
    """Manages SmallWebRTC connections and Pipecat pipelines for active voice sessions."""

    def __init__(self) -> None:
        self.request_handler = SmallWebRTCRequestHandler(
            ice_servers=[IceServer(urls="stun:stun.l.google.com:19302")]
        )
        self.active_sessions: dict[str, dict[str, Any]] = {}

    def get_ice_servers_payload(self) -> list[dict[str, Any]]:
        return [{"urls": "stun:stun.l.google.com:19302"}]

    async def handle_offer(
        self,
        sdp: str,
        sdp_type: str,
        pc_id: str | None,
        session_id: str,
        runner: VoicePipelineRunner,
        db_session: Any | None = None,
    ) -> dict[str, Any]:
        req = SmallWebRTCRequest(sdp=sdp, type=sdp_type, pc_id=pc_id)

        async def on_connection(connection: SmallWebRTCConnection) -> None:
            @connection.event_handler("closed")
            async def _on_closed(_conn: SmallWebRTCConnection) -> None:
                await self.stop_session(session_id)

            for _ in range(12):
                pc = getattr(connection, "pc", None)
                if pc is not None and pc.iceGatheringState == "complete":
                    break
                await asyncio.sleep(0.05)

            vad = SileroVADAnalyzer(
                params=VADParams(
                    confidence=0.5,
                    start_secs=0.2,
                    stop_secs=0.5,
                    min_volume=0.02,
                )
            )
            transport = SmallWebRTCTransport(
                webrtc_connection=connection,
                params=TransportParams(
                    audio_in_enabled=True,
                    audio_out_enabled=True,
                    audio_in_passthrough=True,
                ),
            )
            processor = VoiceSessionProcessor(
                runner=runner,
                connection=connection,
                session_id=session_id,
                vad=vad,
            )
            pipeline = Pipeline([transport.input(), processor, transport.output()])
            task = PipelineTask(
                pipeline,
                params=PipelineParams(
                    audio_in_sample_rate=16000,
                    audio_out_sample_rate=24000,
                ),
            )
            pipecat_runner = PipelineRunner(handle_sigint=False)
            bg_task = asyncio.create_task(pipecat_runner.run(task))
            self.active_sessions[session_id] = {
                "task": task,
                "bg_task": bg_task,
                "connection": connection,
                "db_session": db_session,
            }

        answer = await self.request_handler.handle_web_request(
            request=req,
            webrtc_connection_callback=on_connection,
        )
        return dict(answer) if answer else {}

    async def handle_patch(self, pc_id: str, candidates: list[dict[str, Any]]) -> None:
        ice_candidates = [
            IceCandidate(
                candidate=str(c.get("candidate") or ""),
                sdp_mid=str(c.get("sdp_mid") or ""),
                sdp_mline_index=int(c.get("sdp_mline_index") or 0),
            )
            for c in candidates
        ]
        patch_req = SmallWebRTCPatchRequest(pc_id=pc_id, candidates=ice_candidates)
        await self.request_handler.handle_patch_request(patch_req)

    async def stop_session(self, session_id: str) -> None:
        sess = self.active_sessions.pop(session_id, None)
        if not sess:
            return
        task: PipelineTask | None = sess.get("task")
        bg_task: asyncio.Task[Any] | None = sess.get("bg_task")
        if task is not None:
            try:
                await task.cancel()
            except Exception as exc:
                logger.debug("Error cancelling pipeline task: %s", exc)
        if bg_task is not None and not bg_task.done():
            bg_task.cancel()
        db_session = sess.get("db_session")
        if db_session is not None:
            try:
                await db_session.close()
            except Exception as exc:
                logger.debug("Error closing WebRTC DB session: %s", exc)


webrtc_manager = WebRTCManager()
