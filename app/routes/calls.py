import asyncio
import uuid
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.models.call import CallRequest, CallResponse, CallStatus, TestCallRequest
from app.models.session import create_session, get_session
from app.services import twilio_service
from app.services.scenarios import SCENARIOS, build_scenario_prompt

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/calls", tags=["calls"])


@router.post(
    "/test",
    response_model=CallResponse,
    summary="Place a practice call where the AI plays a customer",
)
async def initiate_test_call(request: TestCallRequest) -> CallResponse:
    """Call the user and play a customer for one of the built-in scenarios.

    The scenario mission becomes the call task, and the play-along /
    stay-on-topic instructions are appended to the normal system prompt, so
    every existing rule (goodbye hang-up, barge-in, etc.) still applies.
    """
    scenario = SCENARIOS[request.scenario]
    session_key = str(uuid.uuid4())

    create_session(
        call_sid=session_key,
        phone_number=request.phone_number,
        task=scenario.mission,
        info={},
        voice_id=request.voice_id,
        extra_prompt=build_scenario_prompt(scenario, request.agent_name),
    )

    try:
        real_sid = await asyncio.to_thread(
            twilio_service.place_call, session_key, request.phone_number
        )
    except Exception as e:
        logger.exception("Failed to place test call: %s", e)
        raise HTTPException(status_code=502, detail=f"Twilio error: {e}") from e

    session = get_session(session_key)
    if session:
        session.twilio_call_sid = real_sid

    logger.info(
        "Test call initiated",
        extra={"session_key": session_key, "sid": real_sid, "scenario": scenario.key},
    )

    return CallResponse(
        call_id=real_sid,
        session_key=session_key,
        status=CallStatus.queued,
        phone_number=request.phone_number,
        message="Test call placed successfully.",
        details={
            "scenario": scenario.key,
            "task_preview": scenario.mission[:120],
            "voice_id": request.voice_id,
        },
    )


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
        real_sid = await asyncio.to_thread(
            twilio_service.place_call, session_key, request.phone_number
        )
    except Exception as e:
        logger.exception("Failed to place call: %s", e)
        raise HTTPException(status_code=502, detail=f"Twilio error: {e}") from e

    # Store the real Twilio SID so the call can be updated mid-call
    session = get_session(session_key)
    if session:
        session.twilio_call_sid = real_sid

    logger.info("Call initiated", extra={"session_key": session_key, "sid": real_sid})

    return CallResponse(
        call_id=real_sid,
        session_key=session_key,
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
        session_key=call_id,
        status=CallStatus(session.status.value),
        phone_number=session.phone_number,
        message=f"Call is {session.status.value}",
        details={"turns": len(session.history)},
    )


# ── Take Over ─────────────────────────────────────────────────────────────────

class TakeoverRequest(BaseModel):
    phone_number: str  # The user's phone number to dial into the conference


@router.post(
    "/{session_key}/takeover",
    summary="Take over the call from the AI",
)
async def takeover_call(session_key: str, request: TakeoverRequest) -> dict:
    """Redirect the recipient into a Twilio Conference and dial the user's phone
    into the same conference. The AI stops processing. Both parties are then
    talking directly — no AI in the middle.
    """
    session = get_session(session_key)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if not session.twilio_call_sid:
        raise HTTPException(status_code=400, detail="Call not yet connected")
    if session.taken_over:
        raise HTTPException(status_code=409, detail="Call already taken over")

    # Flag to stop the AI from processing any more transcripts
    session.taken_over = True

    # Cut off any AI audio still playing on the live Media Stream
    if session.media is not None:
        try:
            await session.media.stop_speaking()
        except Exception as e:
            logger.warning("Could not stop AI audio before takeover: %s", e)

    conference_name = f"takeover-{session_key[:8]}"

    # Redirect the recipient's existing call into a conference
    recipient_twiml = (
        f"<Response>"
        f"<Dial>"
        f"<Conference beep='false' startConferenceOnEnter='true' "
        f"endConferenceOnExit='true'>{conference_name}</Conference>"
        f"</Dial>"
        f"</Response>"
    )
    await twilio_service.update_call(session.twilio_call_sid, recipient_twiml)

    # Dial the user's phone — they join the same conference
    user_twiml = (
        f"<Response>"
        f"<Dial>"
        f"<Conference beep='false' startConferenceOnEnter='true' "
        f"endConferenceOnExit='true'>{conference_name}</Conference>"
        f"</Dial>"
        f"</Response>"
    )
    await asyncio.to_thread(
        twilio_service.place_call_with_twiml,
        request.phone_number,
        user_twiml,
    )

    # Notify any connected monitor clients
    await session.broadcast_to_monitors({"type": "taken_over"})

    logger.info(
        "Call taken over by human",
        extra={"session_key": session_key, "conference": conference_name},
    )

    return {"ok": True, "conference": conference_name}
