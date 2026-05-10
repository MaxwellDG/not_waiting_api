"""Twilio Media Stream WebSocket handler for real-time low-latency conversation.

Flow per call:
  1. POST /stream/twiml/{session_key}   — Twilio fetches TwiML when the call connects.
                                          Returns <Say>greeting</Say> + <Connect><Stream wss://.../>
  2. WS   /stream/ws/{session_key}      — Twilio opens this WebSocket and streams
                                          real-time mulaw audio from the call.
  3. Audio → Deepgram → transcript → Claude → Twilio REST update → speak + re-open stream.
"""

import asyncio
import base64
import json
import logging
import random
from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from app.models.session import get_session, delete_session, SessionStatus
from app.services import claude_service
from app.services.twilio_service import (
    build_stream_twiml, speak_and_listen, speak_and_hang_up,
    update_call, wss_url,
)
from app.services.deepgram_service import DeepgramSession
from app.config import settings

# Natural filler sounds played only when Claude takes more than 2 seconds
_FILLERS = [
    "One sec.",
    "Mhm.",
    "Okay.",
    "Right.",
    "Hmm.",
    "Sure.",
    "Uh huh.",
    "Got it.",
]

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/stream", tags=["stream"])


# ── TwiML webhook ─────────────────────────────────────────────────────────────

@router.post("/twiml/{session_key}", response_class=Response)
async def get_twiml(session_key: str) -> Response:
    """Called by Twilio when the outbound call is answered."""
    session = get_session(session_key)
    if not session:
        logger.warning("TwiML request for unknown session_key: %s", session_key)
        return Response(
            content="<Response><Say>An error occurred.</Say><Hangup/></Response>",
            media_type="application/xml",
        )

    session.status = SessionStatus.in_progress
    opening = await _generate_opening(session)

    # Synthesize the opening through ElevenLabs so the voice is consistent
    play_url = None
    try:
        from app.services.elevenlabs_service import synthesize
        from app.routes.audio import store_audio
        audio_bytes = await synthesize(opening)
        audio_id = store_audio(audio_bytes)
        play_url = f"{settings.public_base_url}/audio/{audio_id}.mp3"
    except Exception as e:
        logger.warning("ElevenLabs failed for opening (%s), falling back to Polly", e)

    twiml = build_stream_twiml(session_key, play_url=play_url)

    # Polly fallback: if ElevenLabs failed, inject a <Say> into the TwiML
    if play_url is None:
        from xml.sax.saxutils import escape
        from app.services.twilio_service import _wss_url
        ws_url = _wss_url(f"/stream/ws/{session_key}")
        twiml = (
            f"<Response>"
            f"<Say voice='Polly.Matthew'>{escape(opening)}</Say>"
            f"<Connect><Stream url='{ws_url}'>"
            f"<Parameter name='session_key' value='{session_key}'/>"
            f"</Stream></Connect>"
            f"</Response>"
        )

    logger.info("Serving TwiML for session %s", session_key)
    return Response(content=twiml, media_type="application/xml")


# ── Media Stream WebSocket ────────────────────────────────────────────────────

@router.websocket("/ws/{session_key}")
async def media_stream(websocket: WebSocket, session_key: str) -> None:
    """Receives Twilio Media Stream audio, transcribes with Deepgram,
    passes transcript to Claude, and speaks the response back via Twilio.
    """
    await websocket.accept()
    logger.info("WebSocket connected for session %s", session_key)

    session = get_session(session_key)
    if not session:
        logger.warning("No session found for %s — closing WebSocket", session_key)
        await websocket.close()
        return

    async def on_transcript(text: str) -> None:
        # Use session-level flag so it persists across WebSocket reconnects
        if session.is_processing:
            logger.debug("Skipping transcript — already processing: %s", text)
            return
        session.is_processing = True
        try:
            logger.info("Processing transcript for %s: %s", session_key, text[:80])
            twilio_sid = session.twilio_call_sid or session_key

            # ── Call Claude; only play a filler if it takes > 2 seconds ────────
            claude_task = asyncio.create_task(
                claude_service.get_response(session, text)
            )

            try:
                # Wait up to 2 s — if Claude responds in time, no filler needed
                response_text = await asyncio.wait_for(
                    asyncio.shield(claude_task), timeout=2.0
                )
            except asyncio.TimeoutError:
                # Claude is still thinking — play a one-off filler sound
                filler_url = await _synthesize_to_url(random.choice(_FILLERS))
                if filler_url:
                    ws = wss_url(f"/stream/ws/{session_key}")
                    filler_twiml = (
                        f"<Response>"
                        f"<Play>{filler_url}</Play>"
                        f"<Connect><Stream url='{ws}'>"
                        f"<Parameter name='session_key' value='{session_key}'/>"
                        f"</Stream></Connect>"
                        f"</Response>"
                    )
                    await update_call(twilio_sid, filler_twiml)

                # Now wait for Claude to actually finish
                response_text = await claude_task
            clean = claude_service.clean_response(response_text)
            end = claude_service.should_end_call(response_text)

            if end:
                logger.info("Task complete — speaking farewell for session %s", session_key)
                await speak_and_hang_up(twilio_sid, clean)
                delete_session(session_key)
            else:
                await speak_and_listen(twilio_sid, session_key, clean)

        except Exception as e:
            logger.exception("Error handling transcript for %s: %s", session_key, e)
        finally:
            session.is_processing = False

    dg = DeepgramSession(on_transcript=on_transcript)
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

            if event == "start":
                session.stream_sid = msg.get("streamSid")
                logger.info("Stream started for session %s, streamSid=%s", session_key, session.stream_sid)

            elif event == "media":
                audio_bytes = base64.b64decode(msg["media"]["payload"])
                await dg.send_audio(audio_bytes)

            elif event == "stop":
                logger.info("Stream stopped for session %s", session_key)
                break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for session %s", session_key)
    except Exception as e:
        logger.exception("Stream error for session %s: %s", session_key, e)
    finally:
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
        except WebSocketDisconnect:
            return


async def _synthesize_to_url(text: str) -> str | None:
    """Synthesize text with ElevenLabs and return a playable URL, or None on failure."""
    try:
        from app.services.elevenlabs_service import synthesize
        from app.routes.audio import store_audio
        audio_bytes = await synthesize(text)
        audio_id = store_audio(audio_bytes)
        return f"{settings.public_base_url}/audio/{audio_id}.mp3"
    except Exception as e:
        logger.warning("Filler synthesis failed: %s", e)
        return None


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
