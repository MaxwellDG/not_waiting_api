"""In-process smoke test of the real /stream endpoints, acting as Twilio.

Creates a session, fetches the TwiML, opens /stream/ws/{key} like Twilio's
Media Stream would, sends `start`, and listens for the AI's opening line
coming back as `media` frames + a `mark` (which it echoes like Twilio).
Uses the real Claude, Deepgram and ElevenLabs keys from .env, but places
no phone call and makes no Twilio API requests.

Usage:  .venv/bin/python scripts/twilio_ws_smoke.py
"""

import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.models.session import create_session, get_session  # noqa: E402

key = "smoke-test"
create_session(call_sid=key, phone_number="+10000000000",
               task="Ask the store whether my order has shipped.", info={})

with TestClient(app) as client:
    twiml = client.post(f"/stream/twiml/{key}").text
    assert "<Connect><Stream" in twiml and "<Play>" not in twiml, twiml
    print("TwiML OK:", twiml[:110], "...")

    with client.websocket_connect(f"/stream/ws/{key}") as ws:
        t0 = time.perf_counter()
        ws.send_text(json.dumps({"event": "connected", "protocol": "Call"}))
        ws.send_text(json.dumps({
            "event": "start", "streamSid": "MZsmoke",
            "start": {"streamSid": "MZsmoke", "callSid": "CAsmoke",
                      "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}},
        }))
        frames, first, mark = 0, None, None
        while mark is None:
            msg = json.loads(ws.receive_text())
            if msg["event"] == "media":
                assert msg["streamSid"] == "MZsmoke"
                assert len(base64.b64decode(msg["media"]["payload"])) == 160
                frames += 1
                first = first or time.perf_counter() - t0
            elif msg["event"] == "mark":
                mark = msg["mark"]["name"]
                ws.send_text(json.dumps({"event": "mark", "streamSid": "MZsmoke",
                                         "mark": {"name": mark}}))
        print(f"opening audio: first frame {first * 1000:.0f} ms after start "
              f"(includes Claude writing the line), {frames} frames "
              f"= {frames * 0.02:.2f}s, mark={mark!r}")
        # one second of caller silence, then hang up like Twilio does
        silence = base64.b64encode(b"\xff" * 160).decode()
        for _ in range(50):
            ws.send_text(json.dumps({"event": "media", "streamSid": "MZsmoke",
                                     "media": {"payload": silence}}))
        time.sleep(0.5)
        ws.send_text(json.dumps({"event": "stop", "streamSid": "MZsmoke"}))
        time.sleep(1.5)  # let the server-side handler finish cleanup
    s = get_session(key)
    print("opening_spoken:", s.opening_spoken, "| media detached:", s.media is None)
print("SMOKE OK")
