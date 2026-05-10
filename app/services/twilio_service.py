import asyncio  # still needed for asyncio.to_thread in speak_and_listen
import logging
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream
from app.config import settings

logger = logging.getLogger(__name__)


def _client() -> Client:
    return Client(settings.twilio_account_sid, settings.twilio_auth_token)


def _wss_url(path: str) -> str:
    """Convert the public base URL to a wss:// WebSocket URL."""
    base = (
        settings.public_base_url
        .replace("https://", "wss://")
        .replace("http://", "ws://")
    )
    return f"{base}{path}"


def wss_url(path: str) -> str:
    """Public alias for _wss_url — use this outside twilio_service."""
    return _wss_url(path)


async def update_call(twilio_call_sid: str, twiml: str) -> None:
    """Push new TwiML to a live call via Twilio REST API."""
    try:
        await asyncio.to_thread(_client().calls(twilio_call_sid).update, twiml=twiml)
    except Exception as e:
        logger.error("Failed to update call %s: %s", twilio_call_sid, e)


def place_call(session_key: str, to: str) -> str:
    """Place an outbound call. Returns the real Twilio call SID."""
    twiml_url = f"{settings.public_base_url}/stream/twiml/{session_key}"
    status_url = f"{settings.public_base_url}/stream/calls/status"

    call = _client().calls.create(
        to=to,
        from_=settings.twilio_phone_number,
        url=twiml_url,
        status_callback=status_url,
        status_callback_method="POST",
    )

    logger.info("Twilio call placed", extra={"twilio_sid": call.sid, "to": to})
    return call.sid


def build_stream_twiml(session_key: str, play_url: str | None = None) -> str:
    """Return TwiML that optionally plays a greeting, then opens a Media Stream WebSocket."""
    response = VoiceResponse()

    if play_url:
        response.play(play_url)

    connect = Connect()
    stream = Stream(url=_wss_url(f"/stream/ws/{session_key}"))
    stream.parameter(name="session_key", value=session_key)
    connect.append(stream)
    response.append(connect)

    return str(response)


async def speak_and_listen(twilio_call_sid: str, session_key: str, text: str, voice_id: str | None = None) -> None:
    """Synthesize Claude's response with ElevenLabs then re-open the Media Stream.

    twilio_call_sid — the real Twilio SID used to update the live call.
    session_key     — our UUID used in the WebSocket URL for session lookup.
    voice_id        — optional ElevenLabs voice override (uses config default if None).
    """
    from app.services.elevenlabs_service import synthesize
    from app.routes.audio import store_audio

    ws_url = _wss_url(f"/stream/ws/{session_key}")

    try:
        audio_bytes = await synthesize(text, voice_id=voice_id)
        audio_id = store_audio(audio_bytes)
        play_url = f"{settings.public_base_url}/audio/{audio_id}.mp3"
        twiml = (
            f"<Response>"
            f"<Play>{play_url}</Play>"
            f"<Connect>"
            f"<Stream url='{ws_url}'>"
            f"<Parameter name='session_key' value='{session_key}'/>"
            f"</Stream>"
            f"</Connect>"
            f"</Response>"
        )
        logger.info("ElevenLabs audio ready for %s", twilio_call_sid)
    except Exception as e:
        logger.warning("ElevenLabs failed (%s), falling back to Polly", e)
        from xml.sax.saxutils import escape
        escaped = escape(text)
        twiml = (
            f"<Response>"
            f"<Say voice='Polly.Matthew'>{escaped}</Say>"
            f"<Connect>"
            f"<Stream url='{ws_url}'>"
            f"<Parameter name='session_key' value='{session_key}'/>"
            f"</Stream>"
            f"</Connect>"
            f"</Response>"
        )

    try:
        await asyncio.to_thread(_client().calls(twilio_call_sid).update, twiml=twiml)
        logger.info("Spoke response", extra={"twilio_sid": twilio_call_sid, "chars": len(text)})
    except Exception as e:
        logger.error("Failed to update call", extra={"twilio_sid": twilio_call_sid, "error": str(e)})


async def speak_and_hang_up(twilio_call_sid: str, text: str, voice_id: str | None = None) -> None:
    """Speak a farewell message with ElevenLabs then immediately hang up.

    Uses <Play><Hangup/> — no stream is re-opened, so the call ends cleanly
    as soon as the audio finishes playing.
    """
    from app.services.elevenlabs_service import synthesize
    from app.routes.audio import store_audio

    try:
        audio_bytes = await synthesize(text, voice_id=voice_id)
        audio_id = store_audio(audio_bytes)
        play_url = f"{settings.public_base_url}/audio/{audio_id}.mp3"
        twiml = (
            f"<Response>"
            f"<Play>{play_url}</Play>"
            f"<Hangup/>"
            f"</Response>"
        )
        logger.info("ElevenLabs farewell ready for %s", twilio_call_sid)
    except Exception as e:
        logger.warning("ElevenLabs failed for farewell (%s), falling back to Polly", e)
        from xml.sax.saxutils import escape
        escaped = escape(text)
        twiml = (
            f"<Response>"
            f"<Say voice='Polly.Matthew'>{escaped}</Say>"
            f"<Hangup/>"
            f"</Response>"
        )

    try:
        await asyncio.to_thread(_client().calls(twilio_call_sid).update, twiml=twiml)
        logger.info("Farewell spoken, call ending", extra={"twilio_sid": twilio_call_sid})
    except Exception as e:
        logger.error("Failed to end call gracefully", extra={"twilio_sid": twilio_call_sid, "error": str(e)})
