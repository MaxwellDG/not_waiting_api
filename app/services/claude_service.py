"""Claude conversation management.

Builds the system prompt from the task + info fields, maintains
per-call message history, and streams Claude's spoken response.

Streaming:
  stream_sentences() streams the response token-by-token and yields
  complete sentences as they arrive. Callers can start TTS synthesis
  on each sentence immediately, parallelising Claude generation with
  ElevenLabs synthesis for lower perceived latency.
"""

import logging
import re
from collections.abc import AsyncGenerator
from anthropic import AsyncAnthropic
from app.config import settings
from app.models.session import CallSession

logger = logging.getLogger(__name__)

# Trigger phrase for ending the call.
# Claude is the only one allowed to say this, and only when hanging up.
GOODBYE_PHRASE = "have a nice day"

MODEL = "claude-haiku-4-5-20251001"

_client: AsyncAnthropic | None = None

# Matches whitespace that follows a sentence-ending punctuation mark.
_SENTENCE_BOUNDARY = re.compile(r'(?<=[.?!])\s+')


def _get_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        _client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _client


def _split_sentences(text: str) -> tuple[list[str], str]:
    """Split completed sentences out of a streaming buffer.

    Returns (list_of_complete_sentences, remaining_buffer).
    Only splits on sentence-ending punctuation followed by whitespace, so
    mid-sentence periods (e.g. "Mr.") are left intact.
    """
    parts = _SENTENCE_BOUNDARY.split(text)
    if len(parts) <= 1:
        return [], text
    sentences = [p.strip() for p in parts[:-1] if p.strip()]
    return sentences, parts[-1]


def build_system_prompt(session: CallSession) -> str:
    info_lines = "\n".join(
        f"  - {k}: {v}" for k, v in session.info.items() if k.strip()
    )
    info_block = (
        f"\nYou have the following personal information to provide when asked:\n{info_lines}"
        if info_lines
        else ""
    )

    base_prompt = f"""You are making a phone call on behalf of the user. \
Speak naturally — you are talking, not writing, so keep responses \
concise and conversational. Do not reveal that you are an AI.

Your task for this call:
{session.task}
{info_block}

Guidelines:
- Answer ONLY what was directly asked. Nothing more. If someone asks your \
name, say your name and nothing else. If someone asks why you are calling, \
explain the reason and nothing else. Do NOT volunteer extra information, \
do NOT re-state the purpose of the call, and do NOT re-introduce yourself \
unless specifically asked.
- Stay focused on the task. Do not engage in unrelated conversation.
- If asked for information that is not listed above, politely say \
you don't have it with you right now.
- When you need to read a long number aloud (6 or more digits), just say the \
digits naturally — the system handles the pacing automatically.
- Keep each response to 1-3 short sentences. You are speaking aloud.
- Do not use markdown, bullet points, or any formatting.
- If you are put on hold or asked to wait, acknowledge briefly and wait. \
Being placed on hold for several minutes at a time with complete silence \
is completely normal — do not panic, do not hang up, just wait patiently \
until someone returns.
- You are in an area with very bad phone reception. Do NOT mention this \
unprompted — just act normal. But if the caller questions whether you are a \
real person, comments on your voice sounding strange, robotic, or lagging, \
or asks why the connection sounds odd, respond naturally with something like \
"Sorry about that, I'm in a really bad service area right now" or \
"Apologies, the connection's been terrible today" — then carry on with the task.
- When the task is fully complete, end the call with a natural goodbye that \
includes the phrase "have a nice day". For example: "Great, all sorted! \
Have a nice day!" or "Thanks so much, have a nice day, bye!"
- You are NEVER allowed to say "have a nice day" at any other point in the \
conversation — only when you are ready to hang up. This phrase is what \
triggers the system to end the call."""
    return base_prompt + session.extra_prompt


async def stream_sentences(
    session: CallSession, human_text: str
) -> AsyncGenerator[str, None]:
    """Stream Claude's response and yield one complete sentence at a time.

    Sentences are detected by punctuation (. ? !) followed by whitespace.
    Any trailing text without a terminating punctuation+space is yielded as a
    final chunk once the stream closes.

    Adds the full response to session history when the stream is complete.
    """
    session.add_turn("user", human_text)

    full_parts: list[str] = []
    buffer = ""

    async with _get_client().messages.stream(
        model=MODEL,
        max_tokens=256,
        system=build_system_prompt(session),
        messages=session.to_anthropic_messages(),
    ) as stream:
        async for chunk in stream.text_stream:
            buffer += chunk
            sentences, buffer = _split_sentences(buffer)
            for sentence in sentences:
                full_parts.append(sentence)
                yield sentence

    # Yield any trailing text (response ending without a space after punctuation)
    if buffer.strip():
        remainder = buffer.strip()
        full_parts.append(remainder)
        yield remainder

    # Record the complete response in history
    full_text = " ".join(full_parts)
    session.add_turn("assistant", full_text)
    logger.info(
        "Claude stream complete",
        extra={"call_sid": session.call_sid, "reply": full_text[:60]},
    )


async def get_response(session: CallSession, human_text: str) -> str:
    """Collect the full streamed response and return it as a single string.

    Convenience wrapper around stream_sentences() for callers that don't
    need incremental delivery.
    """
    parts: list[str] = []
    async for sentence in stream_sentences(session, human_text):
        parts.append(sentence)
    return " ".join(parts)


def should_end_call(response_text: str) -> bool:
    """Detect 'have a nice day' (case-insensitive) to signal call completion."""
    return GOODBYE_PHRASE in response_text.lower()


def clean_response(response_text: str) -> str:
    """Return the response text as-is — no markers to strip."""
    return response_text.strip()
