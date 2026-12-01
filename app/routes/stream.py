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
    build_stream_twiml, update_call, wss_url,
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
        result = await synthesize(opening, voice_id=session.voice_id)
        audio_id = store_audio(result.audio)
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
        # Always forward transcripts to any connected monitors so they can
        # read along with what the recipient is saying in real-time.
        asyncio.create_task(session.broadcast_to_monitors({
            "type": "transcript",
            "text": text,
        }))

        # If a human took over or we're mid-response, don't start another turn.
        if session.taken_over or session.is_processing:
            logger.debug("Skipping transcript — processing=%s taken_over=%s: %s",
                         session.is_processing, session.taken_over, text)
            return
        session.is_processing = True

        # Barge-in: immediately cancel any audio Twilio is currently playing.
        # Pushing a plain <Connect><Stream> TwiML causes Twilio to abort the
        # active <Play> verb and re-open the WebSocket — the AI cuts off
        # instantly and the caller's new words get processed from silence.
        twilio_sid = session.twilio_call_sid
        if twilio_sid:
            ws = wss_url(f"/stream/ws/{session_key}")
            asyncio.create_task(update_call(twilio_sid, (
                f"<Response>"
                f"<Connect><Stream url='{ws}'>"
                f"<Parameter name='session_key' value='{session_key}'/>"
                f"</Stream></Connect>"
                f"</Response>"
            )))

        # Detach into an independent task so it survives WebSocket/Deepgram
        # closure (which happens when the barge-in or filler TwiML re-opens
        # the stream)
        asyncio.create_task(_handle_transcript(session, session_key, text))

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


async def _handle_transcript(session, session_key: str, text: str) -> None:
    """Process a transcript using a streaming + parallel-synthesis pipeline.

    Flow:
      1. Claude streams sentence-by-sentence into a queue.
      2. Each sentence immediately kicks off an ElevenLabs synthesis task.
      3. If no sentence arrives within 2 s, a filler is played while we wait.
      4. Once all sentences and all synthesis tasks are done, a single Twilio
         update delivers the ordered audio — no extra round-trips.

    Runs as an independent asyncio task so it survives WebSocket/Deepgram
    teardown triggered by filler TwiML updates.
    """
    try:
        logger.info("Processing transcript for %s: %s", session_key, text[:80])
        twilio_sid = session.twilio_call_sid or session_key

        # ── 1. Stream Claude sentences into a queue ────────────────────────
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def _stream_to_queue() -> None:
            async for sentence in claude_service.stream_sentences(session, text):
                await sentence_queue.put(sentence)
            await sentence_queue.put(None)  # sentinel — stream is done

        streaming_task = asyncio.create_task(_stream_to_queue())

        # ── 2. Wait up to 2 s for the first sentence ───────────────────────
        try:
            first_sentence = await asyncio.wait_for(
                sentence_queue.get(), timeout=2.0
            )
        except asyncio.TimeoutError:
            # Still thinking — play a filler then wait without a deadline
            filler_url = await _synthesize_to_url(
                random.choice(_FILLERS), voice_id=session.voice_id
            )
            if filler_url:
                ws = wss_url(f"/stream/ws/{session_key}")
                await update_call(twilio_sid, (
                    f"<Response><Play>{filler_url}</Play>"
                    f"<Connect><Stream url='{ws}'>"
                    f"<Parameter name='session_key' value='{session_key}'/>"
                    f"</Stream></Connect></Response>"
                ))
            first_sentence = await sentence_queue.get()

        if first_sentence is None:
            # Empty response from Claude — nothing to play
            return

        # ── 3. Collect remaining sentences; synthesise each in parallel ────
        # Capture the prior assistant turn now. stream_sentences() only
        # appends the current assistant turn after the Claude stream ends,
        # so history still holds the previous turn at this point.
        prior_assistant = ""
        for turn in reversed(session.history):
            if getattr(turn, "role", None) == "assistant":
                prior_assistant = (turn.content or "").strip()
                break

        sentences: list[str] = []
        synthesis_tasks: list[asyncio.Task] = []
        url_map: dict[int, list[str]] = {}

        async def _synthesize_sentence(
            s: str,
            idx: int,
            previous_text: str | None,
            next_text: str | None,
        ) -> None:
            """Synthesize one sentence (handling digit-group pauses) into url_map.

            Uses text-based request stitching (previous_text / next_text),
            not previous_request_ids, so sentences in a turn can still be
            synthesized in parallel as they stream in. next_text is only
            set when already known (e.g. later pause-split chunks of the
            same sentence). Later sentences in the turn are usually not
            known yet, so next_text is typically None at the sentence level.
            """
            from app.services.elevenlabs_service import split_for_pauses, synthesize
            from app.routes.audio import store_audio
            try:
                chunks = split_for_pauses(s)
                urls: list[str] = []
                for i, chunk in enumerate(chunks):
                    preceding = " ".join(chunks[:i]).strip()
                    following = " ".join(chunks[i + 1:]).strip()
                    chunk_prev = " ".join(
                        p for p in (previous_text, preceding) if p
                    ).strip() or None
                    chunk_next = " ".join(
                        p for p in (following, next_text) if p
                    ).strip() or None
                    result = await synthesize(
                        chunk,
                        voice_id=session.voice_id,
                        previous_text=chunk_prev,
                        next_text=chunk_next,
                    )
                    audio_id = store_audio(result.audio)
                    urls.append(f"{settings.public_base_url}/audio/{audio_id}.mp3")
                url_map[idx] = urls
            except Exception as exc:
                logger.warning("Synthesis failed for sentence %d: %s", idx, exc)
                url_map[idx] = []

        def _enqueue_sentence(s: str) -> None:
            # Snapshot previous_text at enqueue time so later sentences
            # don't race into a task that is already running.
            prev_parts = []
            if prior_assistant:
                prev_parts.append(prior_assistant)
            prev_parts.extend(sentences)
            previous_text = " ".join(prev_parts).strip() or None
            idx = len(sentences)
            sentences.append(s)
            # next_text is unknown while sentences are still streaming.
            synthesis_tasks.append(
                asyncio.create_task(
                    _synthesize_sentence(s, idx, previous_text, None)
                )
            )

        _enqueue_sentence(first_sentence)

        # Drain remaining sentences as they arrive from the Claude stream
        while True:
            sentence = await sentence_queue.get()
            if sentence is None:
                break
            _enqueue_sentence(sentence)

        # Wait for all synthesis tasks AND the streaming task (writes history)
        await asyncio.gather(*synthesis_tasks, streaming_task)

        # ── 4. Build audio TwiML fragment from ordered URLs ────────────────
        parts: list[str] = []
        for i in range(len(sentences)):
            urls = url_map.get(i, [])
            for j, url in enumerate(urls):
                parts.append(f"<Play>{url}</Play>")
                if j < len(urls) - 1:
                    parts.append("<Pause length='2'/>")
        audio_fragment = "".join(parts)

        full_response = " ".join(sentences)
        end = claude_service.should_end_call(full_response)
        ws = wss_url(f"/stream/ws/{session_key}")

        # Notify monitors: what the AI is about to say + all audio URLs so the
        # Flutter app can play the actual synthesized audio in real-time.
        all_urls = [url for i in range(len(sentences)) for url in url_map.get(i, [])]
        asyncio.create_task(session.broadcast_to_monitors({
            "type": "ai_speak",
            "text": full_response,
            "urls": all_urls,
        }))

        if end:
            logger.info("Task complete — farewell for session %s", session_key)
            twiml = f"<Response>{audio_fragment}<Hangup/></Response>"
            await update_call(twilio_sid, twiml)
            asyncio.create_task(session.broadcast_to_monitors({"type": "call_ended"}))
            delete_session(session_key)
        else:
            twiml = (
                f"<Response>{audio_fragment}"
                f"<Connect><Stream url='{ws}'>"
                f"<Parameter name='session_key' value='{session_key}'/>"
                f"</Stream></Connect></Response>"
            )
            await update_call(twilio_sid, twiml)

    except Exception as e:
        logger.exception("Error handling transcript for %s: %s", session_key, e)
    finally:
        session.is_processing = False


# ── Monitor WebSocket ─────────────────────────────────────────────────────────

@router.websocket("/monitor/ws/{session_key}")
async def monitor_stream(websocket: WebSocket, session_key: str) -> None:
    """Real-time call monitoring WebSocket for the Flutter app.

    Sends JSON events:
      {"type": "transcript", "text": "..."}      — recipient said something
      {"type": "ai_speak",   "text": "...", "urls": [...]}  — AI is speaking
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


async def _synthesize_to_url(text: str, voice_id: str | None = None) -> str | None:
    """Synthesize text with ElevenLabs and return a playable URL, or None on failure."""
    try:
        from app.services.elevenlabs_service import synthesize
        from app.routes.audio import store_audio
        result = await synthesize(text, voice_id=voice_id)
        audio_id = store_audio(result.audio)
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
