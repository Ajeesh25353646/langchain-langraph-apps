"""Environment-driven settings for the SupportOS voice service.

Everything vendor-specific lives in one place so switching provider or
running fully offline (no API keys) is configuration, not code edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_ELEVENLABS_VOICE_ID = "EXAVITQu4vr4xnSDxMaL"  # "Sarah" (premade; Free-API safe)
DEFAULT_GREETING = "Hi, I'm the SupportOS assistant. How can I help you today?"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class VoiceSettings:
    """All knobs for one voice service process."""

    brain_url: str = "http://localhost:8000"
    cors_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    greeting: str = DEFAULT_GREETING

    # Optional explicit provider override ("deepgram" | "groq" | "local-whisper").
    # Empty means: walk the ordered chain and use the first available provider.
    stt_provider: str = ""
    # Optional explicit provider override ("elevenlabs" | "cartesia" | "kokoro").
    tts_provider: str = ""

    deepgram_api_key: str = ""
    deepgram_model: str = "nova-3"
    # Deepgram streaming finalizes on VAD-stop and replies with a finalized
    # transcript; give Smart-Turn enough budget to wait for that instead of
    # cutting the turn off at the default 0.35s and letting a late transcript
    # start a phantom second turn.
    deepgram_ttfs_p99_latency: float = 2.0

    groq_api_key: str = ""
    groq_model: str = "whisper-large-v3-turbo"

    whisper_model: str = "large-v3-turbo"

    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = DEFAULT_ELEVENLABS_VOICE_ID
    elevenlabs_model: str = "eleven_flash_v2_5"

    cartesia_api_key: str = ""
    cartesia_voice_id: str = ""
    cartesia_model: str = "sonic-latest"

    kokoro_voice_id: str = "af_heart"
    kokoro_model_path: str = ""
    kokoro_voices_path: str = ""

    # Real turn detection (Smart-Turn) instead of raw VAD hangover: the spike
    # measured 100% early cutoffs on thinking pauses with timer-based endpointing.
    use_turn_detector: bool = True
    audio_out_10ms_chunks: int = 2

    # ICE servers for the bot's own WebRTC peer connection. A bot on a NATed
    # VM (GCE external IP is 1:1 NAT) must gather server-reflexive candidates
    # via STUN, otherwise it only advertises its private host candidates.
    ice_servers: tuple[str, ...] = ("stun:stun.l.google.com:19302",)

    @classmethod
    def from_env(cls) -> "VoiceSettings":
        origins = _env("SUPPORTAI_VOICE_CORS_ORIGINS")
        return cls(
            brain_url=_env("SUPPORTOS_BRAIN_URL", "http://localhost:8000").rstrip("/"),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip())
            if origins
            else cls.cors_origins,
            greeting=_env("SUPPORTOS_VOICE_GREETING") or DEFAULT_GREETING,
            stt_provider=_env("SUPPORTOS_STT_PROVIDER").lower(),
            tts_provider=_env("SUPPORTOS_TTS_PROVIDER").lower(),
            deepgram_api_key=_env("DEEPGRAM_API_KEY"),
            deepgram_model=_env("DEEPGRAM_MODEL", "nova-3"),
            deepgram_ttfs_p99_latency=float(
                _env("SUPPORTOS_DEEPGRAM_TTFS_P99", "2.0") or 2.0
            ),
            groq_api_key=_env("GROQ_API_KEY"),
            groq_model=_env("GROQ_MODEL", "whisper-large-v3-turbo"),
            whisper_model=_env("WHISPER_MODEL", "large-v3-turbo"),
            elevenlabs_api_key=_env("ELEVENLABS_API_KEY"),
            elevenlabs_voice_id=_env("ELEVENLABS_VOICE_ID") or DEFAULT_ELEVENLABS_VOICE_ID,
            elevenlabs_model=_env("ELEVENLABS_MODEL", "eleven_flash_v2_5"),
            cartesia_api_key=_env("CARTESIA_API_KEY"),
            cartesia_voice_id=_env("CARTESIA_VOICE_ID"),
            cartesia_model=_env("CARTESIA_MODEL", "sonic-latest"),
            kokoro_voice_id=_env("KOKORO_VOICE_ID", "af_heart"),
            kokoro_model_path=_env("KOKORO_MODEL_PATH"),
            kokoro_voices_path=_env("KOKORO_VOICES_PATH"),
            use_turn_detector=_env_bool("SUPPORTOS_USE_TURN_DETECTOR", True),
            audio_out_10ms_chunks=int(_env("SUPPORTOS_AUDIO_OUT_10MS_CHUNKS", "2") or 2),
            ice_servers=tuple(
                s.strip()
                for s in _env("SUPPORTOS_ICE_SERVERS", "stun:stun.l.google.com:19302").split(",")
                if s.strip()
            ),
        )
