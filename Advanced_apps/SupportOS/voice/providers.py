"""Ordered STT/TTS provider chains with keyless-safe fallbacks.

Selection is deterministic and pure (testable without network or keys):

    STT: Deepgram Nova-3  ->  Groq Whisper  ->  local faster-whisper
    TTS: ElevenLabs Flash ->  Cartesia Sonic ->  local Kokoro (ONNX)

An explicit override (``SUPPORTOS_STT_PROVIDER`` / ``SUPPORTOS_TTS_PROVIDER``)
promotes one provider to the front; it still needs to be available.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Literal

from .config import VoiceSettings

SttProviderName = Literal["deepgram", "groq", "local-whisper"]
TtsProviderName = Literal["elevenlabs", "cartesia", "kokoro"]

STT_ORDER: tuple[str, ...] = ("deepgram", "groq", "local-whisper")
TTS_ORDER: tuple[str, ...] = ("elevenlabs", "cartesia", "kokoro")


class ProviderUnavailableError(RuntimeError):
    """No provider in the chain can run in this environment."""


@dataclass(frozen=True)
class ProviderStatus:
    name: str
    available: bool
    reason: str


def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _ordered(order: tuple[str, ...], preferred: str) -> list[str]:
    if not preferred:
        return list(order)
    if preferred not in order:
        raise ValueError(
            f"Unknown provider {preferred!r}; expected one of {', '.join(order)}"
        )
    return [preferred] + [name for name in order if name != preferred]


def stt_candidates(settings: VoiceSettings) -> list[ProviderStatus]:
    """Every STT provider in priority order with a human-readable readiness note."""

    statuses: list[ProviderStatus] = []
    for name in _ordered(STT_ORDER, settings.stt_provider):
        if name == "deepgram":
            ready = bool(settings.deepgram_api_key)
            reason = "DEEPGRAM_API_KEY present" if ready else "missing DEEPGRAM_API_KEY"
        elif name == "groq":
            ready = bool(settings.groq_api_key)
            reason = "GROQ_API_KEY present" if ready else "missing GROQ_API_KEY"
        else:
            ready = _module_exists("faster_whisper")
            reason = (
                "local package installed (CPU; slow fallback)"
                if ready
                else "faster-whisper not installed"
            )
        statuses.append(ProviderStatus(name, ready, reason))
    return statuses


def tts_candidates(settings: VoiceSettings) -> list[ProviderStatus]:
    """Every TTS provider in priority order with a human-readable readiness note."""

    statuses: list[ProviderStatus] = []
    for name in _ordered(TTS_ORDER, settings.tts_provider):
        if name == "elevenlabs":
            ready = bool(settings.elevenlabs_api_key)
            reason = (
                "ELEVENLABS_API_KEY present (premade voice)"
                if ready
                else "missing ELEVENLABS_API_KEY"
            )
        elif name == "cartesia":
            if not settings.cartesia_api_key:
                ready, reason = False, "missing CARTESIA_API_KEY"
            elif not settings.cartesia_voice_id:
                ready, reason = False, "missing CARTESIA_VOICE_ID"
            else:
                ready, reason = True, "CARTESIA_API_KEY + voice id present"
        else:
            ready = _module_exists("kokoro_onnx")
            reason = (
                "local Kokoro ONNX installed (CPU; slow fallback)"
                if ready
                else "kokoro-onnx not installed"
            )
        statuses.append(ProviderStatus(name, ready, reason))
    return statuses


def resolve_stt(settings: VoiceSettings) -> ProviderStatus:
    for status in stt_candidates(settings):
        if status.available:
            return status
    details = "; ".join(f"{s.name}: {s.reason}" for s in stt_candidates(settings))
    raise ProviderUnavailableError(f"No STT provider available ({details})")


def resolve_tts(settings: VoiceSettings) -> ProviderStatus:
    for status in tts_candidates(settings):
        if status.available:
            return status
    details = "; ".join(f"{s.name}: {s.reason}" for s in tts_candidates(settings))
    raise ProviderUnavailableError(f"No TTS provider available ({details})")


def build_stt(settings: VoiceSettings) -> tuple[str, Any]:
    """Instantiate the resolved Pipecat STT service. Imports are lazy per provider."""

    name = resolve_stt(settings).name
    if name == "deepgram":
        from pipecat.services.deepgram.stt import DeepgramSTTService

        service = DeepgramSTTService(
            api_key=settings.deepgram_api_key,
            settings=DeepgramSTTService.Settings(
                model=settings.deepgram_model,
                language="en",
                interim_results=True,
                smart_format=True,
                punctuate=True,
            ),
            ttfs_p99_latency=settings.deepgram_ttfs_p99_latency,
        )
        return name, service
    if name == "groq":
        from pipecat.services.groq.stt import GroqSTTService

        service = GroqSTTService(
            api_key=settings.groq_api_key,
            settings=GroqSTTService.Settings(
                model=settings.groq_model,
                language="en",
            ),
        )
        return name, service
    from pipecat.services.whisper.stt import WhisperSTTService

    service = WhisperSTTService(
        device="auto",
        settings=WhisperSTTService.Settings(
            model=settings.whisper_model,
            language="en",
        ),
    )
    return name, service


def build_tts(settings: VoiceSettings) -> tuple[str, Any]:
    """Instantiate the resolved Pipecat TTS service. Imports are lazy per provider."""

    name = resolve_tts(settings).name
    if name == "elevenlabs":
        from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

        service = ElevenLabsTTSService(
            api_key=settings.elevenlabs_api_key,
            settings=ElevenLabsTTSService.Settings(
                model=settings.elevenlabs_model,
                voice=settings.elevenlabs_voice_id,
            ),
        )
        return name, service
    if name == "cartesia":
        from pipecat.services.cartesia.tts import CartesiaTTSService

        service = CartesiaTTSService(
            api_key=settings.cartesia_api_key,
            settings=CartesiaTTSService.Settings(
                model=settings.cartesia_model,
                voice=settings.cartesia_voice_id,
            ),
        )
        return name, service
    from pipecat.services.kokoro.tts import KokoroTTSService

    kwargs: dict[str, str] = {}
    if settings.kokoro_model_path:
        kwargs["model_path"] = settings.kokoro_model_path
    if settings.kokoro_voices_path:
        kwargs["voices_path"] = settings.kokoro_voices_path
    service = KokoroTTSService(
        settings=KokoroTTSService.Settings(model="kokoro", voice=settings.kokoro_voice_id),
        **kwargs,
    )
    return name, service


def describe_stack(settings: VoiceSettings) -> dict[str, Any]:
    """Safe description for /health (no secrets; readiness + active provider)."""

    def _summary(candidates: list[ProviderStatus], resolved: ProviderStatus | None):
        return {
            "active": resolved.name if resolved else None,
            "chain": [
                {"name": c.name, "available": c.available, "reason": c.reason}
                for c in candidates
            ],
        }

    try:
        stt_active: ProviderStatus | None = resolve_stt(settings)
    except ProviderUnavailableError:
        stt_active = None
    try:
        tts_active: ProviderStatus | None = resolve_tts(settings)
    except ProviderUnavailableError:
        tts_active = None
    return {
        "stt": _summary(stt_candidates(settings), stt_active),
        "tts": _summary(tts_candidates(settings), tts_active),
    }
