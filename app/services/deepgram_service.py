"""Real-time speech-to-text via Deepgram.

Receives raw mulaw 8kHz audio bytes from Twilio and returns
transcript strings via an async callback.
"""

import asyncio
import logging
import os
import certifi
from collections.abc import Awaitable, Callable
from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveTranscriptionEvents,
    LiveOptions,
)
from app.config import settings

# Fix macOS Python SSL — point to certifi's certificate bundle
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

logger = logging.getLogger(__name__)

TranscriptCallback = Callable[[str], Awaitable[None]]


class DeepgramSession:
    """Wraps a single Deepgram live-transcription connection for one call."""

    def __init__(
        self,
        on_transcript: TranscriptCallback,
        on_interim: TranscriptCallback | None = None,
    ) -> None:
        """on_transcript fires for final transcripts (a finished phrase).
        on_interim (optional) fires for partial, still-changing transcripts;
        the media stream uses it to detect barge-in while the AI is talking.
        """
        self._on_transcript = on_transcript
        self._on_interim = on_interim
        self._connection = None
        self._loop = asyncio.get_event_loop()

    async def start(self) -> None:
        client = DeepgramClient(
            settings.deepgram_api_key,
            DeepgramClientOptions(options={"keepalive": "true"}),
        )

        self._connection = client.listen.asyncwebsocket.v("1")

        self._connection.on(
            LiveTranscriptionEvents.Transcript,
            self._handle_transcript,
        )
        self._connection.on(
            LiveTranscriptionEvents.Error,
            self._handle_error,
        )

        options = LiveOptions(
            model="nova-2-phonecall",   # optimised for phone audio
            language="en-US",
            encoding="mulaw",
            sample_rate=8000,
            channels=1,
            punctuate=True,
            # Interim results are only used for barge-in detection; turns are
            # still driven by final transcripts, exactly as before.
            interim_results=self._on_interim is not None,
            endpointing=500,            # ms of silence before finalising
            smart_format=True,
        )

        started = await self._connection.start(options)
        if not started:
            raise RuntimeError("Failed to open Deepgram WebSocket")

        logger.info("Deepgram session started")

    async def send_audio(self, audio_bytes: bytes) -> None:
        if self._connection:
            await self._connection.send(audio_bytes)

    async def stop(self) -> None:
        if self._connection:
            await self._connection.finish()
            logger.info("Deepgram session closed")

    async def _handle_transcript(self, _client, result, **_kwargs) -> None:
        try:
            alt = result.channel.alternatives[0]
            transcript = alt.transcript.strip()
            if not transcript:
                return
            if getattr(result, "is_final", True):
                logger.debug("Transcript: %s", transcript)
                await self._on_transcript(transcript)
            elif self._on_interim is not None:
                await self._on_interim(transcript)
        except (AttributeError, IndexError):
            pass

    async def _handle_error(self, _client, error, **_kwargs) -> None:
        logger.error("Deepgram error: %s", error)
