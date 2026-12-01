"""Live audio for one call over a single bidirectional Twilio Media Stream.

The Media Stream WebSocket stays open for the whole call. AI speech is
streamed from ElevenLabs (mu-law 8 kHz) and written straight into it as
20 ms `media` frames, so there are no MP3 files, no <Play> verbs and no
stream re-connects between sentences.

  TwilioPlayer  — frames audio, sends `media` / `mark` / `clear` messages and
                  tracks which marks Twilio has played back.
  CallMedia     — turn-taking: opening line, fillers, Claude sentence
                  pipeline, digit-group pauses, barge-in, goodbye hang-up and
                  the Polly <Say> last-resort fallback.

Twilio buffers whatever audio we send and plays it in order, and generation
runs ~4x faster than real time, so sentence N+1 is synthesised while
sentence N is still playing and playback stays gapless. A `mark` after each
sentence tells us when it has actually been heard; `clear` drops everything
still buffered the instant the caller talks over the AI.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

from app.services.audio_utils import FrameChunker, duration_ms, silence, ulaw_to_wav
from app.services.tts_stream import TTSUnavailable

logger = logging.getLogger(__name__)

DIGIT_PAUSE_MS = 2000      # silence between digit groups (was <Pause length='2'/>)
FILLER_AFTER_SECS = 2.0    # play a filler if Claude is slower than this
POLLY_VOICE = "Polly.Matthew"

FILLERS = ["One sec.", "Mhm.", "Okay.", "Right.", "Hmm.", "Sure.", "Uh huh.", "Got it."]

# Short acknowledgements that should NOT cut the AI off mid-sentence.
BACKCHANNEL = {
    "mhm", "mm", "mmm", "hmm", "uh", "huh", "um", "uhhuh", "mhmm", "yeah", "yep",
    "yes", "ok", "okay", "right", "sure", "alright", "cool", "gotcha",
}
# Extra words ignored while the opening line is playing (people say
# "Hello?" when they pick up, and that shouldn't interrupt the AI).
GREETINGS = {"hello", "hi", "hey", "hiya", "speaking", "this", "is", "it"}


def _words(text: str) -> list[str]:
    return [w.replace("-", "") for w in re.findall(r"[a-z'-]+", text.lower())]


def is_backchannel(text: str, opening: bool = False) -> bool:
    """True if `text` is only acknowledgement noise ("mhm", "okay", ...)."""
    words = _words(text)
    if not words:
        return True  # digits/noise only — treat as non-interrupting
    allowed = BACKCHANNEL | GREETINGS if opening else BACKCHANNEL
    return len(words) <= (4 if opening else 3) and all(w in allowed for w in words)


def wants_barge_in(text: str, interim: bool, opening: bool = False) -> bool:
    """Should this caller speech interrupt AI audio that is playing?

    Interim (partial) results need at least two real words so a cough or a
    single mis-heard syllable can't cut the AI off; a final transcript with
    any real (non-backchannel) word interrupts.
    """
    if is_backchannel(text, opening=opening):
        return False
    return len(_words(text)) >= 2 if interim else True


# ── Twilio side ───────────────────────────────────────────────────────────────

class TwilioPlayer:
    """Writes audio to a Twilio bidirectional Media Stream."""

    def __init__(self, send_text: Callable[[str], Awaitable[None]]) -> None:
        self._send_text = send_text
        self.stream_sid: str | None = None
        self._chunker = FrameChunker()
        self._pending: dict[str, asyncio.Future] = {}
        self._unmarked_audio = False
        self._lock = asyncio.Lock()
        self.frames_sent = 0

    @property
    def is_playing(self) -> bool:
        """True while Twilio may still be playing audio we sent."""
        return bool(self._pending) or self._unmarked_audio

    async def _send(self, msg: dict) -> None:
        msg["streamSid"] = self.stream_sid
        await self._send_text(json.dumps(msg))

    async def _send_frames(self, frames: list[bytes]) -> None:
        for frame in frames:
            await self._send({
                "event": "media",
                "media": {"payload": base64.b64encode(frame).decode("ascii")},
            })
            self.frames_sent += 1
        if frames:
            self._unmarked_audio = True

    async def send_audio(self, ulaw: bytes) -> None:
        async with self._lock:
            await self._send_frames(self._chunker.feed(ulaw))

    async def send_silence(self, ms: int) -> None:
        async with self._lock:
            await self._send_frames(self._chunker.flush())
            await self._send_frames(self._chunker.feed(silence(ms)))

    async def mark(self, name: str) -> asyncio.Future:
        """Flush buffered audio, then send a mark.

        Returns a future that resolves True when Twilio reports the mark was
        reached in playback, or False if the audio was cleared (barge-in).
        """
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        async with self._lock:
            await self._send_frames(self._chunker.flush())
            self._pending[name] = fut
            await self._send({"event": "mark", "mark": {"name": name}})
            self._unmarked_audio = False
        return fut

    def on_mark(self, name: str) -> None:
        """Twilio echoed a mark: audio up to that point has been played."""
        fut = self._pending.pop(name, None)
        if fut is not None and not fut.done():
            fut.set_result(True)

    async def clear(self) -> None:
        """Stop playback immediately and drop all buffered audio."""
        async with self._lock:
            self._chunker = FrameChunker()
            await self._send({"event": "clear"})
            self._unmarked_audio = False
            pending, self._pending = self._pending, {}
        for fut in pending.values():
            if not fut.done():
                fut.set_result(False)


# ── Turn-taking ───────────────────────────────────────────────────────────────

@dataclass
class _Turn:
    id: int
    user_text: str | None           # None for the opening line
    history_before: int = 0
    task: asyncio.Task | None = None
    sentences: list[str] = field(default_factory=list)   # sentences sent to TTS
    spoken: list[str] = field(default_factory=list)      # sentences actually heard
    speech_sent: bool = False                             # real (non-filler) audio sent
    claude_done: bool = False
    audio: bytearray = field(default_factory=bytearray)  # copy for the monitor app

    @property
    def is_opening(self) -> bool:
        return self.user_text is None


SentenceStream = Callable[[object, str], AsyncIterator[str]]


class CallMedia:
    """Conversation engine for one open Media Stream."""

    def __init__(
        self,
        session,
        session_key: str,
        player: TwilioPlayer,
        tts,
        *,
        stream_sentences: SentenceStream,
        should_end_call: Callable[[str], bool],
        update_call: Callable[[str, str], Awaitable[None]],
        stream_ws_url: str,
        opening_factory: Callable[[object], Awaitable[str]] | None = None,
        on_call_ended: Callable[[], None] | None = None,
        store_wav: Callable[[bytes], str | None] | None = None,
        split_for_pauses: Callable[[str], list[str]] = lambda s: [s],
        filler_after: float = FILLER_AFTER_SECS,
        digit_pause_ms: int = DIGIT_PAUSE_MS,
    ) -> None:
        self.session = session
        self.session_key = session_key
        self.player = player
        self.tts = tts
        self._stream_sentences = stream_sentences
        self._should_end_call = should_end_call
        self._update_call = update_call
        self._ws_url = stream_ws_url
        self._opening_factory = opening_factory
        self._on_call_ended = on_call_ended
        self._store_wav = store_wav
        self._split = split_for_pauses
        self._filler_after = filler_after
        self._digit_pause_ms = digit_pause_ms

        self.turn: _Turn | None = None
        self._turn_seq = 0
        self._lock = asyncio.Lock()
        self._closed = False
        self.last_ai_text = ""
        self.background: set[asyncio.Task] = set()

    # ── lifecycle ──────────────────────────────────────────────────────────

    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self.background.add(t)
        t.add_done_callback(self.background.discard)
        return t

    async def start(self) -> None:
        """Called on the Twilio `start` event."""
        self._spawn(self.tts.warm_up())
        if not self.session.opening_spoken:
            async with self._lock:
                self._begin_turn(None)

    async def close(self) -> None:
        """Media Stream closed (hang-up, takeover redirect, or <Say> fallback)."""
        self._closed = True
        turn = self.turn
        if turn and turn.task and not turn.task.done():
            turn.task.cancel()
            try:
                await turn.task
            except BaseException:
                pass
        await self.tts.close()

    def _sid(self) -> str:
        return self.session.twilio_call_sid or self.session_key

    def _broadcast(self, event: dict) -> None:
        self._spawn(self.session.broadcast_to_monitors(event))

    # ── caller speech ──────────────────────────────────────────────────────

    async def on_interim(self, text: str) -> None:
        if self._inactive():
            return
        async with self._lock:
            turn = self.turn
            opening = bool(turn and turn.is_opening)
            # "AI is talking" = audio still queued at Twilio, or mid-turn
            # between sentences (next one is being synthesised).
            speaking = self.player.is_playing or bool(
                turn and turn.speech_sent and turn.task and not turn.task.done())
            if speaking and wants_barge_in(text, interim=True, opening=opening):
                logger.info("Barge-in (interim) on %s: %r", self.session_key, text[:60])
                await self._barge_in()

    async def on_final(self, text: str) -> None:
        self._broadcast({"type": "transcript", "text": text})
        if self._inactive():
            return
        async with self._lock:
            turn = self.turn
            active = turn is not None and turn.task is not None and not turn.task.done()
            opening = bool(turn and turn.is_opening and active)

            if active and not turn.is_opening and not turn.speech_sent:
                # Still thinking about the caller's last phrase and they kept
                # talking (Deepgram split one utterance into two finals).
                # Restart the turn with the whole utterance.
                combined = f"{turn.user_text} {text}".strip()
                await self._cancel_turn(turn, discard_history=True)
                self._begin_turn(combined)
                return

            if active or self.player.is_playing:
                if not wants_barge_in(text, interim=False, opening=opening):
                    return  # "mhm" / "okay" while the AI talks: keep talking
                logger.info("Barge-in (final) on %s: %r", self.session_key, text[:60])
                await self._barge_in()

            self._begin_turn(text)

    def _inactive(self) -> bool:
        return self._closed or self.session.taken_over or self.session.ended

    async def stop_speaking(self) -> None:
        """Used by takeover: silence the AI right away."""
        async with self._lock:
            await self._barge_in()

    async def _barge_in(self) -> None:
        await self.player.clear()
        turn = self.turn
        if turn and turn.task and not turn.task.done():
            await self._cancel_turn(turn, discard_history=False)
        await self.tts.reset()
        self._broadcast({"type": "ai_interrupted"})

    async def _cancel_turn(self, turn: _Turn, discard_history: bool) -> None:
        if turn.task and not turn.task.done():
            turn.task.cancel()
            try:
                await turn.task
            except BaseException:
                pass
        hist = self.session.history
        if discard_history:
            del hist[turn.history_before:]
        elif not turn.is_opening:
            # Keep history honest: Claude should only "remember" saying what
            # the caller actually heard before they cut in.
            heard = " ".join(turn.spoken).strip()
            added = hist[turn.history_before:]
            if added and added[-1].role == "assistant":
                if heard:
                    added[-1].content = heard
                else:
                    hist.pop()
            elif heard:
                self.session.add_turn("assistant", heard)
            if heard:
                self.last_ai_text = heard
        if self.turn is turn:
            self.turn = None

    def _begin_turn(self, user_text: str | None) -> _Turn:
        self._turn_seq += 1
        turn = _Turn(id=self._turn_seq, user_text=user_text,
                     history_before=len(self.session.history))
        self.turn = turn
        coro = self._run_opening(turn) if user_text is None else self._run_turn(turn)
        turn.task = asyncio.create_task(coro)
        return turn

    # ── speaking ───────────────────────────────────────────────────────────

    async def _speak_text(self, turn: _Turn, text: str, previous_text: str,
                          new_turn: bool) -> None:
        """Stream one sentence (split at digit groups) into the call."""
        chunks = self._split(text) or [text]
        for i, chunk in enumerate(chunks):
            if i > 0:
                await self.player.send_silence(self._digit_pause_ms)
                turn.audio.extend(silence(self._digit_pause_ms))
            prev = " ".join(p for p in (previous_text, " ".join(chunks[:i])) if p).strip()
            async for audio in self.tts.synth(chunk, previous_text=prev or None,
                                              new_turn=new_turn and i == 0):
                await self.player.send_audio(audio)
                turn.audio.extend(audio)
                turn.speech_sent = True

    async def _speak_sentence(self, turn: _Turn, idx: int, sentence: str,
                              previous_text: str, new_turn: bool) -> asyncio.Future:
        turn.sentences.append(sentence)
        await self._speak_text(turn, sentence, previous_text, new_turn)
        fut = await self.player.mark(f"t{turn.id}-s{idx}")

        def _heard(f: asyncio.Future, s: str = sentence) -> None:
            if not f.cancelled() and f.result():
                turn.spoken.append(s)
        fut.add_done_callback(_heard)
        return fut

    async def _speak_filler(self, turn: _Turn) -> None:
        filler = random.choice(FILLERS)
        try:
            async for audio in self.tts.synth(filler, new_turn=True):
                await self.player.send_audio(audio)
            await self.player.mark(f"t{turn.id}-filler")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a missing filler must never break the turn
            logger.warning("Filler failed: %s", e)

    async def _await_playback(self, fut: asyncio.Future | None, audio_bytes: int) -> bool:
        """Wait until a mark is played; time out a little after the audio length."""
        if fut is None:
            return True
        timeout = duration_ms(audio_bytes) / 1000 + 5.0
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Mark not returned within %.1fs on %s", timeout, self.session_key)
            return True

    def _audio_url(self, turn: _Turn) -> list[str]:
        if not self._store_wav or not turn.audio:
            return []
        try:
            url = self._store_wav(ulaw_to_wav(bytes(turn.audio)))
            return [url] if url else []
        except Exception:
            return []

    async def _run_opening(self, turn: _Turn) -> None:
        try:
            task = self.session.opening_task
            if task is None and self._opening_factory is not None:
                task = self.session.opening_task = asyncio.ensure_future(
                    self._opening_factory(self.session))
            opening = (await task) if task is not None else ""
            if not opening:
                return
            self.session.opening_spoken = True  # never repeat it on a re-connect
            try:
                fut = await self._speak_sentence(turn, 0, opening, "", new_turn=True)
            except TTSUnavailable:
                await self._say_fallback(turn, opening, end=False)
                return
            self.last_ai_text = opening
            self._broadcast({"type": "ai_speak", "text": opening,
                             "urls": self._audio_url(turn)})
            await self._await_playback(fut, len(turn.audio))
        finally:
            if self.turn is turn:
                self.turn = None

    async def _run_turn(self, turn: _Turn) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def _produce() -> None:
            try:
                async for s in self._stream_sentences(self.session, turn.user_text):
                    await queue.put(s)
            finally:
                turn.claude_done = True
                await queue.put(None)

        claude = asyncio.create_task(_produce())
        try:
            try:
                sentence = await asyncio.wait_for(queue.get(), timeout=self._filler_after)
            except asyncio.TimeoutError:
                await self._speak_filler(turn)
                sentence = await queue.get()

            previous = self.last_ai_text
            last_fut: asyncio.Future | None = None
            idx = 0
            while sentence is not None:
                try:
                    last_fut = await self._speak_sentence(
                        turn, idx, sentence, previous, new_turn=(idx == 0))
                except TTSUnavailable as e:
                    logger.error("All ElevenLabs backends failed (%s); using <Say>", e)
                    rest = [sentence]
                    while (s := await queue.get()) is not None:
                        rest.append(s)
                    await claude
                    turn.sentences.extend(rest[1:])
                    full = " ".join(turn.sentences)
                    await self._await_playback(last_fut, len(turn.audio))
                    await self._say_fallback(turn, " ".join(rest),
                                             end=self._should_end_call(full))
                    return
                previous = f"{previous} {sentence}".strip()
                idx += 1
                sentence = await queue.get()

            await claude  # surfaces Claude errors; history is written by now
            if not turn.sentences:
                return
            full = " ".join(turn.sentences)
            self.last_ai_text = full
            self._broadcast({"type": "ai_speak", "text": full,
                             "urls": self._audio_url(turn)})

            if self._should_end_call(full):
                fut = await self.player.mark(f"t{turn.id}-goodbye")
                played = await self._await_playback(fut, len(turn.audio))
                if played and not self._inactive():
                    await self._hang_up()
        except asyncio.CancelledError:
            claude.cancel()
            raise
        except Exception as e:
            logger.exception("Turn failed on %s: %s", self.session_key, e)
        finally:
            if not claude.done():
                claude.cancel()
            if self.turn is turn:
                self.turn = None

    async def _hang_up(self) -> None:
        logger.info("Goodbye played — hanging up %s", self.session_key)
        self.session.ended = True
        await self._update_call(self._sid(), "<Response><Hangup/></Response>")
        self._broadcast({"type": "call_ended"})
        if self._on_call_ended:
            self._on_call_ended()

    async def _say_fallback(self, turn: _Turn, text: str, end: bool) -> None:
        """Last resort: Twilio <Say> (re-opens the stream afterwards)."""
        if self.session.taken_over:
            return
        if turn.is_opening:
            self.session.opening_spoken = True
        self._broadcast({"type": "ai_speak", "text": text, "urls": []})
        say = f"<Say voice='{POLLY_VOICE}'>{escape(text)}</Say>"
        if end:
            self.session.ended = True
            twiml = f"<Response>{say}<Hangup/></Response>"
        else:
            twiml = (
                f"<Response>{say}<Connect><Stream url='{self._ws_url}'>"
                f"<Parameter name='session_key' value='{self.session_key}'/>"
                f"</Stream></Connect></Response>"
            )
        await self._update_call(self._sid(), twiml)
        if end:
            self._broadcast({"type": "call_ended"})
            if self._on_call_ended:
                self._on_call_ended()
