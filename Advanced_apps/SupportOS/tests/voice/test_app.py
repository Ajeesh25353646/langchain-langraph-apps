import pytest

pytest.importorskip("pipecat", reason="voice dependencies not installed")

from fastapi.testclient import TestClient  # noqa: E402

from voice.app import create_voice_app  # noqa: E402
from voice.brain import SupportOSBrainError  # noqa: E402
from voice.config import VoiceSettings  # noqa: E402


class _FakeBrain:
    def __init__(self, ticket_id="ticket-voice-1", fail=False):
        self.ticket_id = ticket_id
        self.fail = fail
        self.closed = False

    async def create_ticket(self):
        if self.fail:
            raise SupportOSBrainError("SupportOS API unreachable")
        return self.ticket_id

    async def aclose(self):
        self.closed = True


def _make_client(settings: VoiceSettings | None = None, brain: _FakeBrain | None = None):
    settings = settings or VoiceSettings()
    brain = brain or _FakeBrain()
    app = create_voice_app(settings, brain_factory=lambda: brain)
    return TestClient(app), brain, app


def test_health_reports_provider_chains_and_webrtc_readiness() -> None:
    settings = VoiceSettings(deepgram_api_key="k", elevenlabs_api_key="k")
    client, _brain, _app = _make_client(settings)
    with client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["stt"]["active"] == "deepgram"
    assert body["tts"]["active"] == "elevenlabs"
    assert body["webrtcReady"] is True
    assert "k" not in str(body["stt"]["chain"][0]["reason"])
    assert "apiKey" not in body


def test_voice_session_creates_ticket_via_brain() -> None:
    settings = VoiceSettings(deepgram_api_key="k", elevenlabs_api_key="k")
    client, brain, _app = _make_client(settings)
    with client:
        response = client.post("/api/voice/session")
    assert response.status_code == 200
    body = response.json()
    assert body["ticketId"] == "ticket-voice-1"
    assert body["stt"] == "deepgram"
    assert brain.closed is True


def test_voice_session_returns_502_when_brain_unreachable() -> None:
    client, _brain, _app = _make_client(brain=_FakeBrain(fail=True))
    with client:
        response = client.post("/api/voice/session")
    assert response.status_code == 502
    assert "unreachable" in response.json()["detail"]


def test_offer_requires_ticket_id_in_request_data() -> None:
    client, _brain, _app = _make_client()
    with client:
        response = client.post(
            "/api/offer",
            json={"sdp": "v=0", "type": "offer"},
        )
    assert response.status_code == 400
    assert "ticketId" in response.json()["detail"]


def test_offer_delegates_to_smallwebrtc_handler(monkeypatch) -> None:
    captured = {}

    async def fake_handle_web_request(self, request, webrtc_connection_callback):
        captured["request"] = request
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": "pc-1"}

    from pipecat.transports.smallwebrtc.request_handler import (
        SmallWebRTCRequestHandler,
    )

    monkeypatch.setattr(
        SmallWebRTCRequestHandler, "handle_web_request", fake_handle_web_request
    )
    client, _brain, _app = _make_client()
    with client:
        response = client.post(
            "/api/offer",
            json={
                "sdp": "v=0 offer",
                "type": "offer",
                "request_data": {"ticketId": "ticket-xyz"},
            },
        )
    assert response.status_code == 200
    assert response.json()["pc_id"] == "pc-1"
    assert captured["request"].request_data == {"ticketId": "ticket-xyz"}
    assert captured["request"].sdp == "v=0 offer"


def test_offer_patch_delegates_candidates(monkeypatch) -> None:
    captured = {}

    async def fake_handle_patch_request(self, request):
        captured["request"] = request

    from pipecat.transports.smallwebrtc.request_handler import (
        SmallWebRTCRequestHandler,
    )

    monkeypatch.setattr(
        SmallWebRTCRequestHandler, "handle_patch_request", fake_handle_patch_request
    )
    client, _brain, _app = _make_client(settings=VoiceSettings(cors_origins=("http://x",)))
    with client:
        response = client.patch(
            "/api/offer",
            json={
                "pc_id": "pc-1",
                "candidates": [
                    {"candidate": "candidate:1 1 udp 1 1.2.3.4 1 typ host", "sdp_mid": "0", "sdp_mline_index": 0}
                ],
            },
        )
    assert response.status_code == 200
    req = captured["request"]
    assert req.pc_id == "pc-1"
    assert len(req.candidates) == 1
    assert req.candidates[0].sdp_mline_index == 0


def test_ice_servers_default_to_google_stun() -> None:
    assert VoiceSettings().ice_servers == ("stun:stun.l.google.com:19302",)


def test_ice_servers_from_env(monkeypatch) -> None:
    monkeypatch.setenv(
        "SUPPORTOS_ICE_SERVERS", "stun:stun.l.google.com:19302, turn:turn.example.org:3478"
    )
    assert VoiceSettings.from_env().ice_servers == (
        "stun:stun.l.google.com:19302",
        "turn:turn.example.org:3478",
    )


def test_cors_preflight_allows_configured_origin() -> None:
    client, _brain, _app = _make_client()
    with client:
        response = client.options(
            "/api/offer",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
