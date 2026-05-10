import logging
import logging.config
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes import calls, stream, audio, voices


# ── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Not Waiting API starting up")
    yield
    logger.info("Not Waiting API shutting down")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Not Waiting API",
    description=(
        "Backend for the Not Waiting app. "
        "Accepts call jobs from the Flutter client and orchestrates "
        "Twilio + Claude + ElevenLabs to make AI-powered phone calls."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten before production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────────────────────

app.include_router(calls.router)
app.include_router(stream.router)
app.include_router(audio.router)
app.include_router(voices.router)


# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/", tags=["health"])
async def health() -> dict:
    return {
        "status": "ok",
        "service": "not-waiting-api",
        "version": app.version,
    }


@app.get("/health", tags=["health"])
async def health_detailed() -> dict:
    return {
        "status": "ok",
        "phases": {
            "phase_1_api": "ready",
            "phase_2_twilio": "ready",
            "phase_3_elevenlabs": "pending",
        },
        "config": {
            "anthropic_configured": bool(settings.anthropic_api_key),
            "twilio_configured": bool(settings.twilio_account_sid),
            "elevenlabs_configured": bool(settings.elevenlabs_api_key),
        },
    }
