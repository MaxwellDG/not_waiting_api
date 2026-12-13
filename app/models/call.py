from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, field_validator


class CallStatus(str, Enum):
    queued = "queued"
    in_progress = "in_progress"
    completed = "completed"
    failed = "failed"


class CallRequest(BaseModel):
    """Payload sent from the Flutter app to initiate a call."""

    phone_number: str = Field(
        ...,
        description="E.164 or common format phone number to call",
        examples=["+15550001234"],
    )
    task: str = Field(
        ...,
        min_length=1,
        description="Natural-language instructions describing what Claude should accomplish on the call",
        examples=["Change my reservation to a 6pm flight on March 15th"],
    )
    info: dict[str, str] = Field(
        default_factory=dict,
        description="Key-value pairs Claude can reference when asked for personal details",
        examples=[{"Name": "Maxwell", "Confirmation number": "ABC123"}],
    )
    voice_id: str | None = Field(
        default=None,
        description="ElevenLabs voice ID to use (optional until phase 3)",
    )

    @field_validator("phone_number")
    @classmethod
    def validate_phone(cls, v: str) -> str:
        digits = "".join(c for c in v if c.isdigit())
        if len(digits) < 10:
            raise ValueError("phone_number must contain at least 10 digits")
        return v.strip()

    @field_validator("task")
    @classmethod
    def validate_task(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("task must not be empty")
        return v


class TestCallRequest(BaseModel):
    """Payload for the app's "Let's test this out" call.

    The AI calls phone_number and plays the customer for the chosen scenario;
    the person who answers plays the business.
    """

    phone_number: str = Field(..., examples=["+16475550123"])
    scenario: str = Field(
        ...,
        description="One of: restaurant, flight, bank",
        examples=["restaurant"],
    )
    voice_id: str | None = Field(
        default=None,
        description="ElevenLabs voice ID for this call (defaults to the .env voice)",
    )
    agent_name: str | None = Field(
        default=None,
        description="The selected agent's name; the AI uses it as its first name",
    )

    @field_validator("phone_number")
    @classmethod
    def validate_phone(cls, v: str) -> str:
        digits = "".join(c for c in v if c.isdigit())
        if len(digits) < 10:
            raise ValueError("phone_number must contain at least 10 digits")
        return v.strip()

    @field_validator("scenario")
    @classmethod
    def validate_scenario(cls, v: str) -> str:
        from app.services.scenarios import SCENARIOS

        key = v.strip().lower()
        if key not in SCENARIOS:
            raise ValueError(f"scenario must be one of: {', '.join(SCENARIOS)}")
        return key

    @field_validator("voice_id", "agent_name")
    @classmethod
    def blank_to_none(cls, v: str | None) -> str | None:
        v = (v or "").strip()
        return v or None


class CallResponse(BaseModel):
    """Response returned after a call is queued."""

    call_id: str
    session_key: str   # Our internal UUID — used for the monitor WebSocket and takeover API
    status: CallStatus
    phone_number: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
