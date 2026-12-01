"""Offline tests for the streaming call-audio path (no network, no Twilio).

Run:  .venv/bin/python -m unittest discover -s tests -v
"""

import asyncio
import base64
import json
import unittest

from app.models.session import CallSession
from app.services.audio_utils import FRAME_BYTES, ULAW_SILENCE, FrameChunker, silence
from app.services.call_media import CallMedia, TwilioPlayer, wants_barge_in
from app.services.elevenlabs_service import split_for_pauses
from app.services.tts_stream import TTSUnavailable


class FakeTwilioWS:
    """Collects what we send to Twilio; can echo marks like Twilio does."""

    def __init__(self):
        self.sent: list[dict] = []
        self.player: TwilioPlayer | None = None
        self.auto_mark = False

    async def send_text(self, text: str) -> None:
        msg = json.loads(text)
        self.sent.append(msg)
        if self.auto_mark and msg["event"] == "mark":
            asyncio.get_running_loop().call_soon(self.player.on_mark, msg["mark"]["name"])

    def events(self):
        return [m["event"] for m in self.sent]

    def audio(self) -> bytes:
        return b"".join(base64.b64decode(m["media"]["payload"])
                        for m in self.sent if m["event"] == "media")

    def marks(self):
        return [m["mark"]["name"] for m in self.sent if m["event"] == "mark"]


class FakeTTS:
    """Yields 3 uneven chunks of a byte unique to each text."""

    def __init__(self, delay=0.005, fail=False):
        self.delay, self.fail = delay, fail
        self.calls: list[tuple[str, str | None, bool]] = []
        self.codes: dict[str, int] = {}
        self.resets = 0

    def code(self, text):
        return self.codes.setdefault(text, 1 + len(self.codes))

    async def warm_up(self):
        pass

    async def synth(self, text, previous_text=None, new_turn=False):
        self.calls.append((text, previous_text, new_turn))
        if self.fail:
            raise TTSUnavailable("down")
        b = bytes([self.code(text)])
        for n in (333, 57, 410):
            await asyncio.sleep(self.delay)
            yield b * n

    async def reset(self):
        self.resets += 1

    async def close(self):
        pass


def make(sentences, *, tts=None, sentence_delay=0.0, end=False, filler_after=1.0):
    ws = FakeTwilioWS()
    player = TwilioPlayer(ws.send_text)
    player.stream_sid = "MZtest"
    ws.player = player
    session = CallSession(call_sid="k", phone_number="+1", task="t", info={})
    session.opening_spoken = True
    session.twilio_call_sid = "CA1"
    updates: list[str] = []
    ended: list[bool] = []

    async def stream_sentences(sess, text):
        sess.add_turn("user", text)
        out = []
        for s in sentences:
            await asyncio.sleep(sentence_delay)
            out.append(s)
            yield s
        sess.add_turn("assistant", " ".join(out))

    async def update_call(sid, twiml):
        updates.append(twiml)

    media = CallMedia(
        session, "k", player, tts or FakeTTS(),
        stream_sentences=stream_sentences,
        should_end_call=lambda t: end and "nice day" in t.lower(),
        update_call=update_call,
        stream_ws_url="wss://x/stream/ws/k",
        on_call_ended=lambda: ended.append(True),
        split_for_pauses=split_for_pauses,
        filler_after=filler_after,
        digit_pause_ms=200,
    )
    return ws, player, session, media, updates, ended


class AudioUtilsTest(unittest.TestCase):
    def test_chunker_preserves_bytes_and_order(self):
        c = FrameChunker()
        data = bytes(range(256)) * 7  # 1792 bytes, not frame aligned
        frames = []
        for i in range(0, len(data), 97):
            frames += c.feed(data[i:i + 97])
        frames += c.flush()
        self.assertTrue(all(len(f) == FRAME_BYTES for f in frames))
        joined = b"".join(frames)
        self.assertEqual(joined[:len(data)], data)
        self.assertEqual(set(joined[len(data):]), {ULAW_SILENCE})

    def test_silence(self):
        s = silence(2000)
        self.assertEqual(len(s), 16000)
        self.assertEqual(set(s), {0xFF})

    def test_barge_in_rules(self):
        self.assertFalse(wants_barge_in("mhm", interim=False))
        self.assertFalse(wants_barge_in("okay yeah", interim=False))
        self.assertTrue(wants_barge_in("wait", interim=False))
        self.assertFalse(wants_barge_in("wait", interim=True))
        self.assertTrue(wants_barge_in("sorry, what was that", interim=True))
        self.assertFalse(wants_barge_in("Hello?", interim=False, opening=True))


class PlayerTest(unittest.IsolatedAsyncioTestCase):
    async def test_media_mark_clear(self):
        ws = FakeTwilioWS()
        p = TwilioPlayer(ws.send_text)
        p.stream_sid = "MZ1"
        await p.send_audio(b"\x01" * 500)
        self.assertEqual(ws.events(), ["media"] * 3)  # 480 bytes framed, 20 held back
        self.assertTrue(p.is_playing)
        fut = await p.mark("a")
        self.assertEqual(ws.events()[-2:], ["media", "mark"])  # remainder flushed first
        self.assertTrue(all(m["streamSid"] == "MZ1" for m in ws.sent))
        p.on_mark("a")
        self.assertTrue(await fut)
        self.assertFalse(p.is_playing)
        fut2 = await p.mark("b")
        await p.clear()
        self.assertFalse(await fut2)           # cleared, never played
        self.assertEqual(ws.events()[-1], "clear")
        p.on_mark("b")                          # Twilio echoes cleared marks; ignored
        self.assertFalse(p.is_playing)


class CallMediaTest(unittest.IsolatedAsyncioTestCase):
    async def test_turn_audio_is_ordered_and_gapless(self):
        ws, player, session, media, updates, _ = make(
            ["First sentence here.", "Second one.", "Third and last."], sentence_delay=0.01)
        ws.auto_mark = True
        await media.on_final("Hi, can you help?")
        await media.turn.task
        tts = media.tts
        expected = b"".join(
            b"".join(bytes([tts.codes[s]]) * n for n in (333, 57, 410)) + b""
            for s in ["First sentence here.", "Second one.", "Third and last."])
        audio = ws.audio()
        # Each sentence's audio is contiguous and in order (padding only at marks)
        stripped = bytes(b for b in audio if b != ULAW_SILENCE)
        self.assertEqual(stripped, expected)
        self.assertEqual(ws.marks(), ["t1-s0", "t1-s1", "t1-s2"])
        self.assertEqual(updates, [])  # no TwiML updates at all
        # stitching context: each sentence gets prior sentences as previous_text
        self.assertEqual(tts.calls[2][1], "First sentence here. Second one.")
        self.assertEqual([c[2] for c in tts.calls], [True, False, False])
        self.assertEqual(session.history[-1].content,
                         "First sentence here. Second one. Third and last.")

    async def test_digit_groups_get_silence_between(self):
        ws, player, session, media, updates, _ = make(["Your number is 123456789."])
        ws.auto_mark = True
        await media.on_final("what's my number")
        await media.turn.task
        texts = [c[0] for c in media.tts.calls]
        self.assertEqual(texts, ["Your number is", "123", "456", "789."])
        audio = ws.audio()
        self.assertIn(bytes([ULAW_SILENCE]) * 1600, audio)  # 200 ms pause frames

    async def test_barge_in_clears_and_truncates_history(self):
        ws, player, session, media, updates, _ = make(
            ["One.", "Two.", "Three."], tts=FakeTTS(delay=0.02))
        await media.on_final("hello there")
        # let the first sentence go out, and Twilio "play" it
        for _ in range(200):
            await asyncio.sleep(0.005)
            if "t1-s0" in ws.marks():
                break
        player.on_mark("t1-s0")
        await asyncio.sleep(0)
        await media.on_interim("mhm")                 # backchannel: keep talking
        self.assertNotIn("clear", ws.events())
        await media.on_interim("wait hold on")        # real barge-in
        self.assertIn("clear", ws.events())
        self.assertIsNone(media.turn)
        self.assertEqual([t.role for t in session.history], ["user", "assistant"])
        self.assertEqual(session.history[-1].content, "One.")
        self.assertGreaterEqual(media.tts.resets, 1)
        # the follow-up final starts a fresh turn
        await media.on_final("wait hold on a second")
        self.assertIsNotNone(media.turn)
        media.turn.task.cancel()

    async def test_split_final_is_merged_while_thinking(self):
        ws, player, session, media, updates, _ = make(["Sure."], sentence_delay=0.3)
        await media.on_final("I need to")
        await asyncio.sleep(0.05)
        await media.on_final("check my order")
        ws.auto_mark = True
        await media.turn.task
        self.assertEqual(session.history[0].content, "I need to check my order")
        self.assertEqual(len([t for t in session.history if t.role == "user"]), 1)

    async def test_filler_when_claude_is_slow(self):
        ws, player, session, media, updates, _ = make(
            ["Got your answer."], sentence_delay=0.15, filler_after=0.05)
        ws.auto_mark = True
        await media.on_final("question")
        await media.turn.task
        self.assertEqual(ws.marks()[0], "t1-filler")
        self.assertEqual(media.tts.calls[-1][0], "Got your answer.")

    async def test_goodbye_hangs_up_only_after_mark(self):
        ws, player, session, media, updates, ended = make(
            ["Thanks, have a nice day."], end=True)
        await media.on_final("that's all")
        for _ in range(200):
            await asyncio.sleep(0.005)
            if "t1-goodbye" in ws.marks():
                break
        await asyncio.sleep(0.02)
        self.assertEqual(updates, [])                # still playing — not hung up
        player.on_mark("t1-s0")
        player.on_mark("t1-goodbye")
        await media.turn.task if media.turn else None
        await asyncio.sleep(0.01)
        self.assertEqual(updates, ["<Response><Hangup/></Response>"])
        self.assertEqual(ended, [True])

    async def test_say_fallback_when_tts_down(self):
        ws, player, session, media, updates, _ = make(
            ["Hello there.", "Second."], tts=FakeTTS(fail=True))
        await media.on_final("hi")
        await media.turn.task
        self.assertEqual(len(updates), 1)
        self.assertIn("<Say voice='Polly.Matthew'>Hello there. Second.</Say>", updates[0])
        self.assertIn("<Connect><Stream url='wss://x/stream/ws/k'>", updates[0])

    async def test_opening_ignores_hello(self):
        ws, player, session, media, updates, _ = make([])
        session.opening_spoken = False
        fut = asyncio.get_running_loop().create_future()
        fut.set_result("Hi, I'm calling about my order.")
        session.opening_task = fut
        await media.start()
        for _ in range(200):
            await asyncio.sleep(0.005)
            if ws.marks():
                break
        await media.on_final("Hello?")
        self.assertNotIn("clear", ws.events())
        self.assertIsNotNone(media.turn)
        self.assertTrue(media.turn.is_opening)
        player.on_mark("t1-s0")
        await media.turn.task
        self.assertTrue(session.opening_spoken)


if __name__ == "__main__":
    unittest.main()
