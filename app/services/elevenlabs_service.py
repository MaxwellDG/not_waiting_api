"""ElevenLabs text-to-speech service.

Converts Claude's text response to natural-sounding MP3 audio
using ElevenLabs' turbo model for low latency.
"""

import logging
import httpx
from app.config import settings

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.elevenlabs.io/v1"

# Voice IDs for easy reference
VOICES = {
    "adam":    "pNInz6obpgDQGcFmaJgB",
    "josh":    "TxGEqnHWrfWFTfGW9XjX",
    "rachel":  "21m00Tcm4TlvDq8ikWAM",
    "bella":   "EXAVITQu4vr4xnSDxMaL",
    "antoni":  "ErXwobaYiN019PkySvjV",
}


async def clone_voice(name: str, audio_files: list[tuple[str, bytes, str]]) -> str:
    """Create an instant voice clone on ElevenLabs from audio samples.

    audio_files: list of (filename, file_bytes, content_type) tuples.
    Returns the new ElevenLabs voice_id.
    """
    url = f"{_BASE_URL}/voices/add"
    headers = {"xi-api-key": settings.elevenlabs_api_key}

    files = [("files", (fname, data, ctype)) for fname, data, ctype in audio_files]
    data = {"name": name, "description": f"Voice clone: {name}"}

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(url, headers=headers, data=data, files=files)
        response.raise_for_status()
        voice_id = response.json()["voice_id"]
        logger.info("ElevenLabs voice cloned: %s → %s", name, voice_id)
        return voice_id


async def delete_voice(voice_id: str) -> None:
    """Delete a cloned voice from ElevenLabs."""
    url = f"{_BASE_URL}/voices/{voice_id}"
    headers = {"xi-api-key": settings.elevenlabs_api_key}
    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.delete(url, headers=headers)
        response.raise_for_status()
        logger.info("ElevenLabs voice deleted: %s", voice_id)


async def synthesize(text: str, voice_id: str | None = None) -> bytes:
    """Convert text to MP3 audio bytes using ElevenLabs.

    Returns raw MP3 bytes ready to be served to Twilio via <Play>.
    Uses eleven_turbo_v2_5 for lowest possible latency.
    """
    vid = voice_id or settings.elevenlabs_voice_id

    url = f"{_BASE_URL}/text-to-speech/{vid}"
    headers = {
        "xi-api-key": settings.elevenlabs_api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "text": text,
        "model_id": "eleven_turbo_v2_5",
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75,
        },
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        logger.info("ElevenLabs synthesized %d chars → %d bytes", len(text), len(response.content))
        return response.content
