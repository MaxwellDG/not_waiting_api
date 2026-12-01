"""Streaming ElevenLabs TTS for live phone calls (mu-law 8 kHz output).

Backends, tried in order for every text segment:

  1. Text-to-Dialogue WebSocket  (wss /v1/text-to-dialogue/stream-input)
     model eleven_v4_turbo, output_format=ulaw_8000. One socket stays open
     for the whole call, so the model keeps conversational context between
     segments (this is the WebSocket equivalent of request stitching).
     Measured on this account: ~190 ms connect, ~170-200 ms to first audio
     per segment, ~4x faster than real time.
  2. REST streaming  (POST /v1/text-to-speech/{voice}/stream)
     same model, ulaw_8000, with previous_text stitching. ~320-360 ms TTFB.
  3. REST streaming with eleven_flash_v2_5 (model fallback).

If every backend fails before any audio is produced, TTSUnavailable is
raised so the caller can fall back to Twilio <Say>.

Only text-to-speech permission is required on the API key.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator

import httpx
import websockets

from app.config import settings
from app.services.elevenlabs_service import _VOICE_SETTINGS, _FALLBACK_MODEL_ID

logger = logging.getLogger(__name__)

OUTPUT_FORMAT = "ulaw_8000"
_TTD_URL = "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input"
_REST_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
_KEEPALIVE_SECS = 10.0      # server closes idle TTD sockets after 20 s
_FIRST_AUDIO_TIMEOUT = 5.0  # give up on a backend if no audio by then
_CHUNK_TIMEOUT = 5.0


class TTSUnavailable(Exception):
    """Raised when no ElevenLabs backend could produce audio for a segment."""


class _DialogueSocket:
    """One persistent Text-to-Dialogue WebSocket, used one segment at a time."""

    def __init__(self, voice_id: str, model_id: str) -> None:
        self.voice_id = voice_id
        self.model_id = model_id
        self._ws = None
        self._keepalive: asyncio.Task | None = None
        self.busy = False  # True while a segment's audio is still arriving

    @property
    def is_open(self) -> bool:
        return self._ws is not None and not self._ws.closed

    async def connect(self) -> None:
        if self.is_open:
            return
        url = (
            f"{_TTD_URL}?model_id={self.model_id}&output_format={OUTPUT_FORMAT}"
            f"&apply_text_normalization=on"
        )
        self._ws = await websockets.connect(
            url,
            extra_headers={"xi-api-key": settings.elevenlabs_api_key},
            open_timeout=5,
            max_size=None,
        )
        await self._ws.send(json.dumps({
            "voices": [self.voice_id],
            "voice_settings": dict(_VOICE_SETTINGS),
        }))
        self._keepalive = asyncio.create_task(self._keepalive_loop())
        logger.info("ElevenLabs TTD socket open (model=%s)", self.model_id)

    async def _keepalive_loop(self) -> None:
        try:
            while self.is_open:
                await asyncio.sleep(_KEEPALIVE_SECS)
                if self.is_open:
                    await self._ws.send(json.dumps({"keep_alive": True}))
        except Exception:
            pass

    async def synth(self, text: str, new_turn: bool) -> AsyncIterator[bytes]:
        await self.connect()
        ws = self._ws
        self.busy = True
        await ws.send(json.dumps({
            "inputs": [{"text": text, "voice_id": self.voice_id, "new_turn": new_turn}],
            "flush": True,
        }))
        got_audio = False
        while True:
            timeout = _CHUNK_TIMEOUT if got_audio else _FIRST_AUDIO_TIMEOUT
            raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            msg = json.loads(raw)
            audio_b64 = msg.get("audio")
            if audio_b64:
                got_audio = True
                yield base64.b64decode(audio_b64)
            if msg.get("is_final_audio_for_turn"):
                self.busy = False
                return
            if "error" in msg or ("message" in msg and "audio" not in msg):
                raise RuntimeError(f"TTD error: {str(msg)[:200]}")

    async def close(self) -> None:
        if self._keepalive:
            self._keepalive.cancel()
            self._keepalive = None
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                await asyncio.wait_for(ws.close(), timeout=2)
            except Exception:
                pass


async def _rest_stream(
    text: str, voice_id: str, model_id: str, previous_text: str | None
) -> AsyncIterator[bytes]:
    payload: dict = {
        "text": text,
        "model_id": model_id,
        "voice_settings": dict(_VOICE_SETTINGS),
        "apply_text_normalization": "on",
    }
    if previous_text:
        payload["previous_text"] = previous_text[-1000:]
    url = _REST_URL.format(voice_id=voice_id) + f"?output_format={OUTPUT_FORMAT}"
    headers = {"xi-api-key": settings.elevenlabs_api_key}
    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0)) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread())[:300]
                raise RuntimeError(f"HTTP {resp.status_code}: {body!r}")
            async for chunk in resp.aiter_bytes():
                if chunk:
                    yield chunk


class StreamingTTS:
    """Per-call streaming TTS with backend + model fallback.

    Use synth() for one segment at a time (the caller serialises segments,
    which preserves output order). Call reset() after a barge-in so any
    audio still in flight for the interrupted segment is discarded.
    """

    def __init__(self, voice_id: str | None = None, mode: str | None = None) -> None:
        self.voice_id = voice_id or settings.elevenlabs_voice_id
        self.model_id = settings.elevenlabs_model_id
        self.mode = (mode or settings.elevenlabs_stream_mode).lower()
        self._ttd: _DialogueSocket | None = None
        self._ttd_failures = 0  # consecutive; stop trying TTD after 2
        self.last_backend = ""

    def _ttd_usable(self) -> bool:
        return (
            self.mode == "ttd"
            and self._ttd_failures < 2
            and self.model_id.startswith(("eleven_v3", "eleven_v4"))
        )

    async def warm_up(self) -> None:
        """Open the TTD socket ahead of the first utterance (best effort)."""
        if not self._ttd_usable():
            return
        try:
            if self._ttd is None:
                self._ttd = _DialogueSocket(self.voice_id, self.model_id)
            await self._ttd.connect()
        except Exception as e:
            logger.warning("TTD warm-up failed (%s); will use REST streaming", e)
            await self._drop_ttd()
            self._ttd_failures += 1

    async def synth(
        self,
        text: str,
        previous_text: str | None = None,
        new_turn: bool = False,
    ) -> AsyncIterator[bytes]:
        """Yield mu-law 8 kHz audio for `text`, falling back across backends."""
        text = text.replace("[PAUSE]", " ").strip()
        if not text:
            return

        attempts: list[tuple[str, object]] = []
        if self._ttd_usable():
            attempts.append(("ttd", None))
        attempts.append(("rest", self.model_id))
        if self.model_id != _FALLBACK_MODEL_ID:
            attempts.append(("rest", _FALLBACK_MODEL_ID))

        errors: list[str] = []
        for backend, model in attempts:
            produced = False
            try:
                if backend == "ttd":
                    if self._ttd is None:
                        self._ttd = _DialogueSocket(self.voice_id, self.model_id)
                    gen = self._ttd.synth(text, new_turn=new_turn)
                    label = f"ttd:{self.model_id}"
                else:
                    gen = _rest_stream(text, self.voice_id, model, previous_text)
                    label = f"rest:{model}"
                async for chunk in gen:
                    if not produced:
                        produced = True
                        self.last_backend = label
                    yield chunk
                if backend == "ttd":
                    self._ttd_failures = 0
                return
            except asyncio.CancelledError:
                await self.reset()
                raise
            except GeneratorExit:
                await self.reset()
                raise
            except Exception as e:
                errors.append(f"{backend}:{model or self.model_id}: {e}")
                logger.warning("TTS backend %s failed for %r: %s",
                               backend, text[:40], str(e)[:200])
                if backend == "ttd":
                    await self._drop_ttd()
                    self._ttd_failures += 1
                if produced:
                    # Partial audio already went out; don't repeat the segment.
                    return
        raise TTSUnavailable("; ".join(errors))

    async def _drop_ttd(self) -> None:
        if self._ttd is not None:
            await self._ttd.close()
            self._ttd = None

    async def reset(self) -> None:
        """Discard in-flight audio (barge-in). The next synth() reconnects."""
        if self._ttd is not None and self._ttd.busy:
            await self._drop_ttd()
            if self._ttd_usable():
                asyncio.create_task(self.warm_up())

    async def close(self) -> None:
        await self._drop_ttd()
