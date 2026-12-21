import pytest

from voice import providers
from voice.config import VoiceSettings
from voice.providers import (
    STT_ORDER,
    TTS_ORDER,
    ProviderUnavailableError,
    describe_stack,
    resolve_stt,
    resolve_tts,
    stt_candidates,
    tts_candidates,
)


def _fake_modules(monkeypatch, installed: set[str]) -> None:
    monkeypatch.setattr(providers, "_module_exists", lambda name: name in installed)


def test_order_follows_recorded_decision() -> None:
    assert STT_ORDER == ("deepgram", "groq", "local-whisper")
    assert TTS_ORDER == ("elevenlabs", "cartesia", "kokoro")


def test_keyless_environment_falls_back_to_local(monkeypatch) -> None:
    _fake_modules(monkeypatch, {"faster_whisper", "kokoro_onnx"})
    settings = VoiceSettings()

    assert resolve_stt(settings).name == "local-whisper"
    assert resolve_tts(settings).name == "kokoro"
    stt = stt_candidates(settings)
    assert [c.name for c in stt] == ["deepgram", "groq", "local-whisper"]
    assert stt[0].available is False and "DEEPGRAM_API_KEY" in stt[0].reason
    assert stt[2].available is True


def test_cloud_keys_pick_primary_providers(monkeypatch) -> None:
    _fake_modules(monkeypatch, set())
    settings = VoiceSettings(deepgram_api_key="k", elevenlabs_api_key="k")

    assert resolve_stt(settings).name == "deepgram"
    assert resolve_tts(settings).name == "elevenlabs"


def test_fallback_when_primary_key_missing(monkeypatch) -> None:
    _fake_modules(monkeypatch, set())
    settings = VoiceSettings(groq_api_key="k", cartesia_api_key="k", cartesia_voice_id="voice-1")

    assert resolve_stt(settings).name == "groq"
    assert resolve_tts(settings).name == "cartesia"


def test_cartesia_without_voice_id_is_not_available(monkeypatch) -> None:
    _fake_modules(monkeypatch, set())
    settings = VoiceSettings(cartesia_api_key="k")
    cartesia = next(c for c in tts_candidates(settings) if c.name == "cartesia")
    assert cartesia.available is False
    assert "CARTESIA_VOICE_ID" in cartesia.reason


def test_explicit_override_moves_provider_to_front(monkeypatch) -> None:
    _fake_modules(monkeypatch, {"faster_whisper", "kokoro_onnx"})
    settings = VoiceSettings(
        deepgram_api_key="k",
        groq_api_key="k",
        stt_provider="groq",
        tts_provider="kokoro",
    )

    assert resolve_stt(settings).name == "groq"
    assert stt_candidates(settings)[0].name == "groq"
    assert resolve_tts(settings).name == "kokoro"


def test_unknown_override_raises() -> None:
    settings = VoiceSettings(stt_provider="nope")
    with pytest.raises(ValueError, match="Unknown provider"):
        stt_candidates(settings)


def test_no_provider_available_raises(monkeypatch) -> None:
    _fake_modules(monkeypatch, set())
    settings = VoiceSettings()
    with pytest.raises(ProviderUnavailableError, match="No STT provider available"):
        resolve_stt(settings)
    with pytest.raises(ProviderUnavailableError, match="No TTS provider available"):
        resolve_tts(settings)


def test_describe_stack_is_secret_free(monkeypatch) -> None:
    _fake_modules(monkeypatch, {"faster_whisper", "kokoro_onnx"})
    settings = VoiceSettings(
        deepgram_api_key="super-secret-deepgram",
        elevenlabs_api_key="super-secret-eleven",
    )
    stack = describe_stack(settings)
    assert stack["stt"]["active"] == "deepgram"
    assert stack["tts"]["active"] == "elevenlabs"
    assert "super-secret" not in str(stack)
    assert stack["stt"]["chain"][0] == {
        "name": "deepgram",
        "available": True,
        "reason": "DEEPGRAM_API_KEY present",
    }
