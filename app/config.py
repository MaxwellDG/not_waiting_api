from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Anthropic
    anthropic_api_key: str = ""

    # Twilio
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""

    # Deepgram
    deepgram_api_key: str = ""

    # Public URL (ngrok in dev, real domain in prod)
    public_base_url: str = "https://your-ngrok-url.ngrok-free.app"

    # ElevenLabs
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "pNInz6obpgDQGcFmaJgB"  # Adam (default)
    elevenlabs_model_id: str = "eleven_v4_turbo"
    # How live call audio is streamed: "ttd" = persistent Text-to-Dialogue
    # WebSocket (lowest latency for v4), "rest" = REST /stream per sentence.
    # Either way it falls back to REST, then Flash v2.5, then Twilio <Say>.
    elevenlabs_stream_mode: str = "ttd"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()
