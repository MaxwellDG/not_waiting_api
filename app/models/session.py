from dataclasses import dataclass, field
from enum import Enum


class SessionStatus(str, Enum):
    queued = "queued"
    ringing = "ringing"
    in_progress = "in_progress"
    completed = "completed"
    failed = "failed"


@dataclass
class ConversationTurn:
    role: str          # "user" | "assistant"
    content: str


@dataclass
class CallSession:
    """In-memory state for a single active call.

    Keyed by Twilio call_sid in the session store.
    Phase 2 stores this in memory; a database will be added later.
    """
    call_sid: str
    phone_number: str
    task: str
    info: dict[str, str]
    voice_id: str | None = None
    status: SessionStatus = SessionStatus.queued
    history: list[ConversationTurn] = field(default_factory=list)
    twilio_call_sid: str | None = None  # Real Twilio SID (used to update the live call)
    stream_sid: str | None = None       # Twilio Media Stream SID
    is_processing: bool = False         # True while handling a transcript (persists across WS reconnects)

    def add_turn(self, role: str, content: str) -> None:
        self.history.append(ConversationTurn(role=role, content=content))

    def to_anthropic_messages(self) -> list[dict]:
        return [{"role": t.role, "content": t.content} for t in self.history]


# ── Global in-memory session store ───────────────────────────────────────────
# Maps call_sid → CallSession. Replaced by a DB in a future phase.

_sessions: dict[str, CallSession] = {}


def create_session(
    call_sid: str,
    phone_number: str,
    task: str,
    info: dict[str, str],
    voice_id: str | None = None,
) -> CallSession:
    session = CallSession(
        call_sid=call_sid,
        phone_number=phone_number,
        task=task,
        info=info,
        voice_id=voice_id,
    )
    _sessions[call_sid] = session
    return session


def get_session(call_sid: str) -> CallSession | None:
    return _sessions.get(call_sid)


def delete_session(call_sid: str) -> None:
    _sessions.pop(call_sid, None)
