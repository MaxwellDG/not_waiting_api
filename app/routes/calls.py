import uuid
import logging
from fastapi import APIRouter, HTTPException
from app.models.call import CallRequest, CallResponse, CallStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/calls", tags=["calls"])


@router.post(
    "/initiate",
    response_model=CallResponse,
    summary="Initiate an AI phone call",
    description=(
        "Accepts a phone number, task instructions, and personal info fields. "
        "Returns a call ID and queued status. "
        "Twilio + ElevenLabs integration will be wired in subsequent phases."
    ),
)
async def initiate_call(request: CallRequest) -> CallResponse:
    call_id = str(uuid.uuid4())

    logger.info(
        "Call queued",
        extra={
            "call_id": call_id,
            "phone_number": request.phone_number,
            "task_preview": request.task[:80],
            "info_keys": list(request.info.keys()),
        },
    )

    # ── Phase 1: stub ────────────────────────────────────────
    # Real implementation (phase 2+) will:
    #   1. Use Twilio to place an outbound call
    #   2. Stream audio via Twilio Media Streams
    #   3. Run Claude in a loop to respond to the human
    #   4. Synthesise speech with ElevenLabs (cloned voice)
    # ────────────────────────────────────────────────────────

    return CallResponse(
        call_id=call_id,
        status=CallStatus.queued,
        phone_number=request.phone_number,
        message="Call queued successfully. Twilio integration coming in phase 2.",
        details={
            "task_preview": request.task[:120],
            "info_fields": list(request.info.keys()),
            "voice_id": request.voice_id,
        },
    )


@router.get(
    "/{call_id}",
    response_model=CallResponse,
    summary="Get call status",
    description="Look up the current status of a call by its ID.",
)
async def get_call_status(call_id: str) -> CallResponse:
    # Phase 1: stub — in phase 2 this will query a database or Twilio
    raise HTTPException(
        status_code=404,
        detail=f"Call {call_id!r} not found. Status tracking will be added in phase 2.",
    )
