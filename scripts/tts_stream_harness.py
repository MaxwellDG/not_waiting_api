"""Live check of the streaming TTS path (real ElevenLabs, no phone call).

Runs a fake Claude turn through the exact same CallMedia/TwilioPlayer code
the phone call uses, captures the Twilio `media` frames it would send, and
writes them to:
    /tmp/nw_stream_test.ulaw   raw 8 kHz mu-law (what Twilio receives)
    /tmp/nw_stream_test.wav    same audio as a normal WAV you can play

Usage:  .venv/bin/python scripts/tts_stream_harness.py [ttd|rest]
"""

import asyncio
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.session import CallSession  # noqa: E402
from app.services.audio_utils import duration_ms, ulaw_to_wav  # noqa: E402
from app.services.call_media import CallMedia, TwilioPlayer  # noqa: E402
from app.services.elevenlabs_service import split_for_pauses  # noqa: E402
from app.services.tts_stream import StreamingTTS  # noqa: E402

SENTENCES = [
    "Hi, thanks for picking up.",
    "I'm calling to check on an order I placed last week.",
    "The confirmation number is 48151623.",
    "Could you tell me when it's expected to ship?",
]


async def main(mode: str) -> None:
    frames: list[bytes] = []
    marks: list[tuple[str, float]] = []
    t0 = time.perf_counter()
    first_audio = None

    player: TwilioPlayer

    async def send_text(text: str) -> None:
        nonlocal first_audio
        msg = json.loads(text)
        if msg["event"] == "media":
            if first_audio is None:
                first_audio = time.perf_counter() - t0
            frames.append(base64.b64decode(msg["media"]["payload"]))
        elif msg["event"] == "mark":
            marks.append((msg["mark"]["name"], time.perf_counter() - t0))
            asyncio.get_running_loop().call_soon(player.on_mark, msg["mark"]["name"])

    player = TwilioPlayer(send_text)
    player.stream_sid = "MZharness"
    session = CallSession(call_sid="harness", phone_number="", task="", info={})
    session.opening_spoken = True

    async def fake_claude(sess, text):
        sess.add_turn("user", text)
        for s in SENTENCES:
            await asyncio.sleep(0.15)  # roughly Claude's per-sentence pace
            yield s
        sess.add_turn("assistant", " ".join(SENTENCES))

    async def no_update(sid, twiml):
        print("TwiML update (fallback) would be sent:", twiml[:120])

    tts = StreamingTTS(mode=mode)
    await tts.warm_up()
    media = CallMedia(
        session, "harness", player, tts,
        stream_sentences=fake_claude,
        should_end_call=lambda t: False,
        update_call=no_update,
        stream_ws_url="wss://example/stream/ws/harness",
        split_for_pauses=split_for_pauses,
    )
    t0 = time.perf_counter()
    await media.on_final("Hello?")
    await media.turn.task
    total = time.perf_counter() - t0
    await tts.close()

    ulaw = b"".join(frames)
    Path("/tmp/nw_stream_test.ulaw").write_bytes(ulaw)
    Path("/tmp/nw_stream_test.wav").write_bytes(ulaw_to_wav(ulaw))
    print(f"mode={mode} backend={tts.last_backend}")
    print(f"first audio frame after {first_audio * 1000:.0f} ms "
          f"(includes 150 ms simulated Claude delay)")
    print(f"generated {duration_ms(ulaw) / 1000:.2f}s of audio in {total:.2f}s "
          f"({len(frames)} x 20 ms frames)")
    print("marks:", ", ".join(f"{n}@{t * 1000:.0f}ms" for n, t in marks))
    print("wrote /tmp/nw_stream_test.ulaw and /tmp/nw_stream_test.wav")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ttd"))
