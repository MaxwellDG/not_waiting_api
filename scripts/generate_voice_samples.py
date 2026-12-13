"""Generate the short agent voice samples bundled in the Flutter app.

Usage (from not_waiting_api/):
    .venv/bin/python scripts/generate_voice_samples.py

Uses the backend's ElevenLabs key and configured model (settings.
elevenlabs_model_id) through app.services.elevenlabs_service.synthesize().
Writes one MP3 per voice to ../not_waiting/assets/voice_samples/<voice_id>.mp3
so the app can play them offline without holding an API key.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.services.elevenlabs_service import synthesize  # noqa: E402

SAMPLE_TEXT = "Hi, I'll make the call for you."

# Premade ElevenLabs voices offered on the app's "Pick an agent" screen.
# Keep in sync with lib/models/agent_voice.dart in the Flutter app.
VOICES = {
    "Rachel": "21m00Tcm4TlvDq8ikWAM",
    "Adam": "pNInz6obpgDQGcFmaJgB",
    "Sarah": "EXAVITQu4vr4xnSDxMaL",
    "Charlie": "IKne3meq5aSn9XLyUdCD",
    "Daniel": "onwK4e9ZLuTAKqWW03F9",
    "Lily": "pFZP5JQG7iQjIQuC4Bku",
}

OUT_DIR = (
    Path(__file__).resolve().parents[2] / "not_waiting" / "assets" / "voice_samples"
)


async def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name, voice_id in VOICES.items():
        for attempt in range(5):
            try:
                result = await synthesize(SAMPLE_TEXT, voice_id=voice_id)
                break
            except Exception as e:  # rate limits etc.
                if attempt == 4:
                    print(f"FAIL {name} ({voice_id}): {e}")
                    failures += 1
                    result = None
                    break
                await asyncio.sleep(3)
        if result is None:
            continue
        path = OUT_DIR / f"{voice_id}.mp3"
        path.write_bytes(result.audio)
        print(f"OK   {name:8s} {voice_id} {len(result.audio):6d} bytes model={result.model_id}")
    print(f"Configured model: {settings.elevenlabs_model_id}; output: {OUT_DIR}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
