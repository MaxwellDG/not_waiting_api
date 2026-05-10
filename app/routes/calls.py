import uuid
import logging
from fastapi import APIRouter, HTTPException
from app.models.call import CallRequest, CallResponse, CallStatus
from app.models.session import create_session, get_session
from app.services import twilio_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/calls", tags=["calls"])


@router.post(
    "/initiate",
    response_model=CallResponse,
    summary="Initiate an AI phone call",
)
async def initiate_call(request: CallRequest) -> CallResponse:
    # Use a UUID as a stable key we can reference before Twilio assigns a SID.
    # Twilio will call our TwiML URL which includes this key, and we look up
    # the session from it. Twilio replaces it with the real call_sid on connect.
    session_key = str(uuid.uuid4())

    create_session(
        call_sid=session_key,
        phone_number=request.phone_number,
        task=request.task,
        info=request.info,
        voice_id=request.voice_id,
    )

    try:
        real_sid = await _place_call(session_key, request.phone_number)
    except Exception as e:
        logger.exception("Failed to place call: %s", e)
        raise HTTPException(status_code=502, detail=f"Twilio error: {e}") from e

    # Store the real Twilio SID so speak_and_listen can update the live call
    session = get_session(session_key)
    if session:
        session.twilio_call_sid = real_sid

    logger.info("Call initiated", extra={"session_key": session_key, "sid": real_sid})

    return CallResponse(
        call_id=real_sid,
        status=CallStatus.queued,
        phone_number=request.phone_number,
        message="Call placed successfully. Claude will speak when answered.",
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
)
async def get_call_status(call_id: str) -> CallResponse:
    session = get_session(call_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Call {call_id!r} not found")

    return CallResponse(
        call_id=call_id,
        status=CallStatus(session.status.value),
        phone_number=session.phone_number,
        message=f"Call is {session.status.value}",
        details={"turns": len(session.history)},
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _place_call(session_key: str, phone_number: str) -> str:
    """Wraps the synchronous Twilio SDK call in a thread."""
    import asyncio
    return await asyncio.to_thread(
        twilio_service.place_call, session_key, phone_number
    )
