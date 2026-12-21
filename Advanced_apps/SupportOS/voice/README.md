# SupportOS Voice Channel (Phase 3)

Browser WebRTC voice calls into the **same SupportOS brain** as text chat: one
ticket, one timeline, same guardrails/triage/policy. Built on
[Pipecat](https://docs.pipecat.ai) 1.18 with provider fallback chains chosen
from the spike measurements (see `spikes/voice-vendor-spike/results/decision-record.md`).

## Pipeline

```
browser mic --WebRTC--> STT -> Smart-Turn user aggregator
      -> SupportOSBrainProcessor (POST /api/tickets/{id}/messages, reads SSE)
      -> TTS -> WebRTC speaker
```

- **STT chain:** Deepgram Nova-3 (streaming) -> Groq Whisper large-v3-turbo -> local faster-whisper
- **TTS chain:** ElevenLabs Flash v2.5 (premade voice `Sarah`) -> Cartesia Sonic -> local Kokoro (ONNX)
- **Turn detection:** Pipecat Smart-Turn (`LocalSmartTurnAnalyzerV3`) + Silero VAD — not raw VAD hangover
- **Barge-in:** user speech interrupts TTS; the brain processor drops any in-flight answer whose generation is stale
- Provider selection is pure config (`.env`); keys never appear in responses or logs

The first provider in the chain whose key (and, for Cartesia, voice id; for
local, package) is present becomes active. With no keys at all, the service
still runs on local Whisper + Kokoro (CPU-slow, honest fallback).

## Run

```bash
# 1) SupportOS brain API (text + voice share this)
uvicorn support_api.app:create_app --factory --port 8000   # or: python api_server.py

# 2) Voice service
pip install -r voice/requirements-voice.txt
python -m voice          # listens on 0.0.0.0:8100 by default

# 3) Frontend
cd frontend && npm install && npm run dev
```

Open Customer Studio, then click **Start voice call** above the composer. The
browser POSTs the WebRTC offer to `/api/offer` with `request_data.ticketId`
set to the open ticket, so spoken turns land in that same ticket.

## Environment

| Variable | Purpose |
|---|---|
| `SUPPORTOS_BRAIN_URL` | SupportOS API base URL (default `http://localhost:8000`) |
| `DEEPGRAM_API_KEY` | STT primary (Nova-3 streaming) |
| `GROQ_API_KEY` | STT fallback (Whisper large-v3-turbo batch) |
| `ELEVENLABS_API_KEY` | TTS primary (Flash v2.5, premade voice) |
| `ELEVENLABS_VOICE_ID` | Override voice (default `EXAVITQu4vr4xnSDxMaL` = Sarah) |
| `CARTESIA_API_KEY` / `CARTESIA_VOICE_ID` | TTS fallback (Sonic) |
| `KOKORO_MODEL_PATH` / `KOKORO_VOICES_PATH` | Optional local Kokoro ONNX overrides |
| `SUPPORTOS_STT_PROVIDER` / `SUPPORTOS_TTS_PROVIDER` | Force a provider to the front of its chain |
| `SUPPORTOS_VOICE_CORS_ORIGINS` | Comma-separated allowed frontend origins |
| `NEXT_PUBLIC_VOICE_API_URL` | Frontend -> voice service URL (default `http://localhost:8100`) |

`GET /api/health` reports the resolved STT/TTS chain for the running process
(names, availability, reasons — never key values).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | provider chain status + WebRTC readiness |
| POST | `/api/voice/session` | create a fresh SupportOS ticket for a standalone call |
| POST | `/api/offer` | WebRTC SDP offer; requires `request_data.ticketId` |
| PATCH | `/api/offer` | trickle ICE candidates |

## Tests

Install in a **separate venv / service** from the text API: `requirements-api.txt` pins
`sentence-transformers==3.1.0` (numpy<2) while `pipecat-ai[kokoro]` requires numpy>=2, so
the two dependency sets do not resolve together in one environment (the voice service is
its own process anyway).

```bash
pip install -r voice/requirements-voice.txt
pytest tests/voice -q
```

Covers provider ordering/fallbacks, SSE parsing (complete/review/conflict/network
errors), brain-processor frame streaming + interruption drop, pipeline wiring,
and the voice FastAPI endpoints (including CORS + offer validation).

## Not in this cut (follow-ups)

- Mid-call provider failover (currently chosen at session start), filler
  policy for slow retrieval, partial-transcript prefetch, persistent
  checkpointer / call recording, and voice Eval pack (spoken golden set,
  pause/interruption battery) — Phase 3 exit evidence still to be published.
