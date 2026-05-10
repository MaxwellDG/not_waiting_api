"""Claude conversation management.

Builds the system prompt from the task + info fields, maintains
per-call message history, and returns Claude's spoken response.
"""

import logging
from anthropic import AsyncAnthropic
from app.config import settings
from app.models.session import CallSession

logger = logging.getLogger(__name__)

# Trigger phrase for ending the call.
# Claude is the only one allowed to say this, and only when hanging up.
GOODBYE_PHRASE = "have a nice day"

_client: AsyncAnthropic | None = None


def _get_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        _client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _client


def build_system_prompt(session: CallSession) -> str:
    info_lines = "\n".join(
        f"  - {k}: {v}" for k, v in session.info.items() if k.strip()
    )
    info_block = (
        f"\nYou have the following personal information to provide when asked:\n{info_lines}"
        if info_lines
        else ""
    )

    return f"""You are making a phone call on behalf of the user. \
Speak naturally — you are talking, not writing, so keep responses \
concise and conversational. Do not reveal that you are an AI.

Your task for this call:
{session.task}
{info_block}

Guidelines:
- Stay focused on the task. Do not engage in unrelated conversation.
- If asked for information that is not listed above, politely say \
you don't have it with you right now.
- Keep each response to 1-3 short sentences. You are speaking aloud.
- Do not use markdown, bullet points, or any formatting.
- If you are put on hold or asked to wait, acknowledge briefly and wait.
- When the task is fully complete, end the call with a natural goodbye that \
includes the phrase "have a nice day". For example: "Great, all sorted! \
Have a nice day!" or "Thanks so much, have a nice day, bye!"
- You are NEVER allowed to say "have a nice day" at any other point in the \
conversation — only when you are ready to hang up. This phrase is what \
triggers the system to end the call."""


async def get_response(session: CallSession, human_text: str) -> str:
    """Add the human's utterance to history, call Claude, return response text."""
    session.add_turn("user", human_text)

    response = await _get_client().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        system=build_system_prompt(session),
        messages=session.to_anthropic_messages(),
    )

    reply = response.content[0].text.strip()
    session.add_turn("assistant", reply)

    logger.info(
        "Claude response",
        extra={
            "call_sid": session.call_sid,
            "human": human_text[:60],
            "reply": reply[:60],
        },
    )

    return reply


def should_end_call(response_text: str) -> bool:
    """Detect 'have a nice day' (case-insensitive) to signal call completion."""
    return GOODBYE_PHRASE in response_text.lower()


def clean_response(response_text: str) -> str:
    """Return the response text as-is — no markers to strip."""
    return response_text.strip()
