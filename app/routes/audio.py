"""Serves ElevenLabs-generated audio clips to Twilio's <Play> verb.

Flow:
  1. speak_and_listen() calls ElevenLabs → gets MP3 bytes
  2. MP3 bytes stored here in memory under a UUID key
  3. Twilio TwiML contains <Play>https://our-server/audio/{id}.mp3</Play>
  4. Twilio GETs the audio from this endpoint and plays it on the call
"""

import uuid
import logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/audio", tags=["audio"])

# In-memory store: audio_id → MP3 bytes
# Entries are short-lived (one per Claude response); cleared after serving.
_store: dict[str, bytes] = {}


def store_audio(audio_bytes: bytes) -> str:
    """Save audio bytes and return the ID to use in the <Play> URL."""
    audio_id = str(uuid.uuid4())
    _store[audio_id] = audio_bytes
    return audio_id


@router.get("/{audio_id}.mp3")
async def serve_audio(audio_id: str) -> Response:
    """Serve a previously stored MP3 clip to Twilio."""
    audio_bytes = _store.pop(audio_id, None)  # serve once, then discard
    if audio_bytes is None:
        logger.warning("Audio not found: %s", audio_id)
        raise HTTPException(status_code=404, detail="Audio not found")

    logger.debug("Serving audio %s (%d bytes)", audio_id, len(audio_bytes))
    return Response(content=audio_bytes, media_type="audio/mpeg")
