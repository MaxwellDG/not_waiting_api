"""Small, dependency-free helpers for 8 kHz G.711 mu-law telephone audio.

Twilio Media Streams carry mono mu-law at 8000 Hz. One byte = one sample,
so a 20 ms frame is exactly 160 bytes. ElevenLabs can return this format
directly (output_format=ulaw_8000), so no transcoding is needed on the
call path. The PCM/WAV helpers below are only used for the monitor app
and for local test files.
"""

from __future__ import annotations

import io
import struct
import wave

SAMPLE_RATE = 8000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000  # 160 bytes per 20 ms frame
ULAW_SILENCE = 0xFF  # mu-law encoding of a zero sample


def silence(ms: int) -> bytes:
    """Return `ms` milliseconds of mu-law silence, rounded to whole frames."""
    frames = max(0, round(ms / FRAME_MS))
    return bytes([ULAW_SILENCE]) * (frames * FRAME_BYTES)


def duration_ms(ulaw: bytes | int) -> int:
    n = ulaw if isinstance(ulaw, int) else len(ulaw)
    return n * 1000 // SAMPLE_RATE


class FrameChunker:
    """Re-chunk arbitrary-size audio into fixed 20 ms frames.

    ElevenLabs chunks are not frame-aligned; Twilio plays best with steady
    small frames. Leftover bytes are carried into the next feed() so no
    sample is ever dropped or reordered. flush() pads the final partial
    frame with silence.
    """

    def __init__(self, frame_bytes: int = FRAME_BYTES) -> None:
        self.frame_bytes = frame_bytes
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self._buf.extend(data)
        n = len(self._buf) // self.frame_bytes * self.frame_bytes
        if not n:
            return []
        out = [bytes(self._buf[i:i + self.frame_bytes]) for i in range(0, n, self.frame_bytes)]
        del self._buf[:n]
        return out

    def flush(self) -> list[bytes]:
        if not self._buf:
            return []
        pad = self.frame_bytes - len(self._buf)
        frame = bytes(self._buf) + bytes([ULAW_SILENCE]) * pad
        self._buf.clear()
        return [frame]


def _ulaw_byte_to_linear(u: int) -> int:
    u = ~u & 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    sample = ((mantissa << 3) + 0x84) << exponent
    sample -= 0x84
    return -sample if sign else sample


_ULAW_TABLE = [_ulaw_byte_to_linear(i) for i in range(256)]


def ulaw_to_pcm16(ulaw: bytes) -> bytes:
    """Decode mu-law bytes to little-endian signed 16-bit PCM."""
    return struct.pack(f"<{len(ulaw)}h", *(_ULAW_TABLE[b] for b in ulaw))


def ulaw_to_wav(ulaw: bytes) -> bytes:
    """Wrap mu-law audio as a standard 8 kHz 16-bit PCM WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(ulaw_to_pcm16(ulaw))
    return buf.getvalue()
