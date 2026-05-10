"""Voice cloning endpoints.

POST /voices/clone  — Upload audio samples → create ElevenLabs voice clone → return voice_id
DELETE /voices/{voice_id} — Remove a cloned voice from ElevenLabs
"""

import logging
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from app.services.elevenlabs_service import clone_voice, delete_voice

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/voices", tags=["voices"])


@router.post("/clone")
async def create_voice_clone(
    name: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict:
    """Accept audio clips and create an ElevenLabs instant voice clone.

    Returns the voice_id to store in the Flutter voice profile.
    """
    if not files:
        raise HTTPException(status_code=400, detail="At least one audio file is required")

    audio_files = []
    for f in files:
        data = await f.read()
        content_type = f.content_type or "audio/mpeg"
        audio_files.append((f.filename or "clip.mp3", data, content_type))
        logger.info("Received clip: %s (%d bytes)", f.filename, len(data))

    try:
        voice_id = await clone_voice(name=name, audio_files=audio_files)
    except Exception as e:
        logger.exception("Voice cloning failed: %s", e)
        raise HTTPException(status_code=502, detail=f"ElevenLabs error: {e}") from e

    return {"voice_id": voice_id, "name": name}


@router.delete("/{voice_id}")
async def remove_voice_clone(voice_id: str) -> dict:
    """Delete a cloned voice from ElevenLabs."""
    try:
        await delete_voice(voice_id)
    except Exception as e:
        logger.exception("Failed to delete voice %s: %s", voice_id, e)
        raise HTTPException(status_code=502, detail=f"ElevenLabs error: {e}") from e

    return {"ok": True, "voice_id": voice_id}
