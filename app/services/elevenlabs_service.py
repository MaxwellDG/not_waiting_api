"""ElevenLabs text-to-speech service.

Converts Claude's text response to natural-sounding MP3 audio
using ElevenLabs' turbo model for low latency.

Number pacing:
  Long digit sequences (6+ digits) are auto-split into groups with [PAUSE]
  markers. split_for_pauses() returns individual text chunks; callers
  synthesize each chunk separately and insert Twilio <Pause> verbs between
  them. This is 100 % reliable — no SSML required.
"""

import logging
import re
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
    "Antoni":  "ErXwobaYiN019PkySvjV",
}


def _group_digits(digits: str) -> str:
    """Split a digit string into groups with [PAUSE] between them.

    A [PAUSE] is also prepended so that whatever text precedes the number
    (e.g. "Your confirmation number is") gets synthesized on its own, then
    there is a pause before the very first digit group is read out.

    Group size rules:
      - divisible by 4 → groups of 4
      - divisible by 3 → groups of 3
      - otherwise      → groups of 2 (trailing single digit allowed)
    """
    n = len(digits)
    size = 4 if n % 4 == 0 else (3 if n % 3 == 0 else 2)
    groups = [digits[i:i+size] for i in range(0, n, size)]
    return "[PAUSE] " + " [PAUSE] ".join(groups)


def _insert_number_pauses(text: str) -> str:
    """Auto-insert [PAUSE] into any bare digit sequence of 6 or more digits.

    Sequences already broken up by spaces or [PAUSE] are left untouched.
    """
    return re.sub(r'\b(\d{6,})\b', lambda m: _group_digits(m.group(0)), text)


def split_for_pauses(text: str) -> list[str]:
    """Return a list of text chunks that should each be synthesized separately.

    Inserts [PAUSE] markers for digit groups, then splits on them.
    Each chunk is synthesized with ElevenLabs and played via a Twilio <Play>;
    Twilio <Pause> verbs are inserted between chunks by the caller.
    """
    text = _insert_number_pauses(text)
    chunks = [c.strip() for c in text.split("[PAUSE]")]
    return [c for c in chunks if c]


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
    """Convert text to MP3 audio bytes using ElevenLabs turbo model.

    Any [PAUSE] markers are stripped before synthesis — callers that need
    pacing between digit groups should use split_for_pauses() to get
    individual chunks and synthesize each one separately.
    """
    vid = voice_id or settings.elevenlabs_voice_id

    # Strip any stray [PAUSE] markers — pacing is handled at the TwiML level
    clean_text = text.replace("[PAUSE]", " ").strip()

    url = f"{_BASE_URL}/text-to-speech/{vid}"
    headers = {
        "xi-api-key": settings.elevenlabs_api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "text": clean_text,
        "model_id": "eleven_turbo_v2_5",
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75,
        },
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        logger.info(
            "ElevenLabs synthesized %d chars → %d bytes",
            len(clean_text), len(response.content),
        )
        return response.content
