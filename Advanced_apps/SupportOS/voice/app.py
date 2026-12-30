"""FastAPI voice service for SupportOS (browser WebRTC via SmallWebRTC).

Endpoints:
- ``GET  /api/health``            -> provider chains + which ones are active
- ``POST /api/voice/session``     -> create a fresh SupportOS ticket for a call
- ``POST /api/offer``             -> WebRTC SDP offer; starts a voice bot bound
                                     to ``request_data.ticketId``
- ``PATCH /api/offer``            -> trickle ICE candidates

The browser calls ``/api/offer`` with ``request_data: {"ticketId": ...}`` so a
voice call and the text chat share one SupportOS ticket timeline.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .brain import SupportOSBrain, SupportOSBrainError
from .config import VoiceSettings
from .pipeline import run_voice_bot
from .providers import describe_stack

logger = logging.getLogger(__name__)

BrainFactory = Callable[[], SupportOSBrain]


def create_voice_app(
    settings: VoiceSettings | None = None,
    *,
    brain_factory: BrainFactory | None = None,
) -> FastAPI:
    """Build the voice FastAPI app. ``brain_factory`` is injectable for tests."""

    settings = settings or VoiceSettings.from_env()
    get_brain: BrainFactory = brain_factory or (lambda: SupportOSBrain(settings.brain_url))

    small_webrtc_error: str | None = None
    handler: Any = None
    try:
        from pipecat.transports.smallwebrtc.connection import IceServer
        from pipecat.transports.smallwebrtc.request_handler import (
            SmallWebRTCRequestHandler,
        )

        ice_servers = [IceServer(urls=[url]) for url in settings.ice_servers] or None
        handler = SmallWebRTCRequestHandler(ice_servers=ice_servers)
    except Exception as exc:  # noqa: BLE001 - service still serves /health + /session
        small_webrtc_error = f"{type(exc).__name__}: {exc}"
        logger.warning("SmallWebRTC unavailable: %s", small_webrtc_error)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if handler is not None:
            await handler.close()

    app = FastAPI(title="SupportOS Voice", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        stack = describe_stack(settings)
        ready = bool(stack["stt"]["active"] and stack["tts"]["active"] and handler is not None)
        return {
            "status": "ok" if ready else "degraded",
            "service": "supportos-voice",
            "version": __version__,
            "brainUrl": settings.brain_url,
            "webrtcReady": handler is not None,
            "webrtcError": small_webrtc_error,
            "stt": stack["stt"],
            "tts": stack["tts"],
        }

    @app.post("/api/voice/session")
    async def create_session() -> dict[str, Any]:
        """Create a fresh SupportOS ticket for a standalone voice call."""

        brain = get_brain()
        try:
            ticket_id = await brain.create_ticket()
        except SupportOSBrainError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            await brain.aclose()
        stack = describe_stack(settings)
        return {
            "ticketId": ticket_id,
            "stt": stack["stt"]["active"],
            "tts": stack["tts"]["active"],
        }

    @app.post("/api/offer")
    async def offer(
        background_tasks: BackgroundTasks,
        payload: dict[str, Any] = Body(...),
    ) -> dict[str, Any]:
        if handler is None:
            raise HTTPException(
                status_code=503,
                detail=f"SmallWebRTC transport unavailable: {small_webrtc_error}",
            )
        sdp = payload.get("sdp")
        offer_type = payload.get("type")
        if not isinstance(sdp, str) or not isinstance(offer_type, str):
            raise HTTPException(status_code=422, detail="sdp and type are required")
        request_data = payload.get("request_data")
        ticket_id = (
            request_data.get("ticketId") if isinstance(request_data, dict) else None
        )
        if not isinstance(ticket_id, str) or not ticket_id.strip():
            raise HTTPException(
                status_code=400,
                detail="request_data.ticketId is required to bind this call to a ticket",
            )

        from pipecat.transports.smallwebrtc.request_handler import SmallWebRTCRequest

        request = SmallWebRTCRequest(
            sdp=sdp,
            type=offer_type,
            pc_id=payload.get("pc_id"),
            restart_pc=payload.get("restart_pc"),
            request_data=request_data,
        )
        async def connection_callback(connection: Any) -> None:
            background_tasks.add_task(
                run_voice_bot,
                connection,
                settings,
                ticket_id.strip(),
                brain_factory=get_brain,
            )

        answer = await handler.handle_web_request(
            request=request,
            webrtc_connection_callback=connection_callback,
        )
        if not answer:
            raise HTTPException(status_code=500, detail="No WebRTC answer produced")
        return answer

    @app.patch("/api/offer")
    async def offer_patch(payload: dict[str, Any] = Body(...)) -> dict[str, str]:
        if handler is None:
            raise HTTPException(
                status_code=503,
                detail=f"SmallWebRTC transport unavailable: {small_webrtc_error}",
            )
        from pipecat.transports.smallwebrtc.request_handler import (
            IceCandidate,
            SmallWebRTCPatchRequest,
        )

        pc_id = payload.get("pc_id")
        if not isinstance(pc_id, str) or not pc_id:
            raise HTTPException(status_code=422, detail="pc_id is required")
        candidates = []
        for raw in payload.get("candidates") or []:
            if not isinstance(raw, dict):
                continue
            candidates.append(
                IceCandidate(
                    candidate=str(raw.get("candidate") or ""),
                    sdp_mid=raw.get("sdp_mid"),
                    sdp_mline_index=raw.get("sdp_mline_index"),
                )
            )
        request = SmallWebRTCPatchRequest(pc_id=pc_id, candidates=candidates)
        await handler.handle_patch_request(request)
        return {"status": "success"}

    return app
