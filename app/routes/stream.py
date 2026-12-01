"""Twilio Media Stream WebSocket handler for real-time low-latency conversation.

Flow per call:
  1. POST /stream/twiml/{session_key}  — Twilio fetches TwiML when the call is
                                         answered. We return <Connect><Stream>
                                         right away and start writing the
                                         opening line in the background.
  2. WS   /stream/ws/{session_key}     — one bidirectional Media Stream for the
                                         whole call. Caller audio → Deepgram;
                                         AI speech is streamed from ElevenLabs
                                         straight back down the same socket
                                         (see app/services/call_media.py).
"""

import asyncio
import base64
import json
import logging
from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from app.models.session import get_session, delete_session, SessionStatus
from app.services import claude_service
from app.services.call_media import CallMedia, TwilioPlayer
from app.services.deepgram_service import DeepgramSession
from app.services.elevenlabs_service import split_for_pauses
from app.services.tts_stream import StreamingTTS
from app.services.twilio_service import build_stream_twiml, update_call, wss_url
from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/stream", tags=["stream"])


# ── TwiML webhook ─────────────────────────────────────────────────────────────

@router.post("/twiml/{session_key}", response_class=Response)
async def get_twiml(session_key: str) -> Response:
    """Called by Twilio when the outbound call is answered.

    Returns immediately so the stream opens fast; the opening line is
    generated in parallel and spoken through the stream once it connects.
    """
    session = get_session(session_key)
    if not session:
        logger.warning("TwiML request for unknown session_key: %s", session_key)
        return Response(
            content="<Response><Say>An error occurred.</Say><Hangup/></Response>",
            media_type="application/xml",
        )

    session.status = SessionStatus.in_progress
    if session.opening_task is None and not session.opening_spoken:
        session.opening_task = asyncio.create_task(_generate_opening(session))

    logger.info("Serving TwiML for session %s", session_key)
    return Response(content=build_stream_twiml(session_key), media_type="application/xml")


# ── Media Stream WebSocket ────────────────────────────────────────────────────

@router.websocket("/ws/{session_key}")
async def media_stream(websocket: WebSocket, session_key: str) -> None:
    """Bidirectional Twilio Media Stream: listen with Deepgram, speak by
    streaming ElevenLabs mu-law audio back into the same socket."""
    await websocket.accept()
    logger.info("WebSocket connected for session %s", session_key)

    session = get_session(session_key)
    if not session:
        logger.warning("No session found for %s — closing WebSocket", session_key)
        await websocket.close()
        return

    player = TwilioPlayer(websocket.send_text)
    media = CallMedia(
        session,
        session_key,
        player,
        StreamingTTS(voice_id=session.voice_id),
        stream_sentences=claude_service.stream_sentences,
        should_end_call=claude_service.should_end_call,
        update_call=update_call,
        stream_ws_url=wss_url(f"/stream/ws/{session_key}"),
        opening_factory=_generate_opening,
        on_call_ended=lambda: delete_session(session_key),
        store_wav=_store_wav_url,
        split_for_pauses=split_for_pauses,
    )
    session.media = media

    dg = DeepgramSession(on_transcript=media.on_final, on_interim=media.on_interim)
    try:
        await dg.start()
        logger.info("Deepgram session started for %s", session_key)
    except Exception as e:
        logger.error("Failed to start Deepgram for %s: %s", session_key, e)
        await websocket.close()
        return

    try:
        async for raw in _ws_messages(websocket):
            msg = json.loads(raw)
            event = msg.get("event")

            if event == "media":
                await dg.send_audio(base64.b64decode(msg["media"]["payload"]))

            elif event == "mark":
                player.on_mark(msg.get("mark", {}).get("name", ""))

            elif event == "start":
                session.stream_sid = msg.get("streamSid") or msg.get("start", {}).get("streamSid")
                player.stream_sid = session.stream_sid
                logger.info("Stream started for session %s, streamSid=%s",
                            session_key, session.stream_sid)
                asyncio.create_task(media.start())

            elif event == "stop":
                logger.info("Stream stopped for session %s", session_key)
                break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for session %s", session_key)
    except Exception as e:
        logger.exception("Stream error for session %s: %s", session_key, e)
    finally:
        await media.close()
        if session.media is media:
            session.media = None
        await dg.stop()
        logger.info("Deepgram session closed for %s", session_key)


# ── Status callback ───────────────────────────────────────────────────────────

@router.post("/calls/status")
async def call_status(request: Request) -> dict:
    """Twilio posts call status updates here."""
    form = await request.form()
    call_sid = form.get("CallSid", "unknown")
    status = form.get("CallStatus", "unknown")

    logger.info("Call status update — sid=%s status=%s", call_sid, status)

    if status in ("completed", "failed", "busy", "no-answer", "canceled"):
        from app.models.session import _sessions
        for key, sess in list(_sessions.items()):
            if sess.twilio_call_sid == call_sid or sess.call_sid == call_sid:
                delete_session(key)
                break

    return {"ok": True}


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _ws_messages(ws: WebSocket):
    """Async generator yielding raw text messages from the WebSocket."""
    while True:
        try:
            yield await ws.receive_text()
        except (WebSocketDisconnect, RuntimeError):
            return


def _store_wav_url(wav: bytes) -> str:
    """Keep a WAV copy of AI speech so the monitor app can play it."""
    from app.routes.audio import store_wav
    return f"{settings.public_base_url}/audio/{store_wav(wav)}.wav"


# ── Monitor WebSocket ─────────────────────────────────────────────────────────

@router.websocket("/monitor/ws/{session_key}")
async def monitor_stream(websocket: WebSocket, session_key: str) -> None:
    """Real-time call monitoring WebSocket for the Flutter app.

    Sends JSON events:
      {"type": "transcript", "text": "..."}      — recipient said something
      {"type": "ai_speak",   "text": "...", "urls": [...]}  — AI spoke (urls: WAV copy)
      {"type": "ai_interrupted"}                  — caller talked over the AI
      {"type": "call_ended"}                      — call finished naturally
      {"type": "taken_over"}                      — human took over the call
    """
    await websocket.accept()
    session = get_session(session_key)
    if not session:
        await websocket.close(code=4004, reason="Session not found")
        return

    session.monitor_clients.append(websocket)
    logger.info("Monitor connected for session %s (total=%d)",
                session_key, len(session.monitor_clients))
    try:
        # Keep the connection alive — we only push events, but handle pings
        while True:
            try:
                await websocket.receive_text()
            except WebSocketDisconnect:
                break
    finally:
        if websocket in session.monitor_clients:
            session.monitor_clients.remove(websocket)
        logger.info("Monitor disconnected for session %s", session_key)


async def _generate_opening(session) -> str:
    """Ask Claude for a natural opening line based on the task."""
    try:
        prompt = (
            f"You are about to call someone. Your task is: {session.task}\n\n"
            "Write a single natural opening sentence you would say when they pick up. "
            "Be polite and get to the point quickly. No more than 20 words."
        )
        from anthropic import AsyncAnthropic
        from app.config import settings as cfg

        client = AsyncAnthropic(api_key=cfg.anthropic_api_key)
        resp = await client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=60,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text.strip().strip('"')
    except Exception:
        return "Hello, I'm calling to get some help today."
