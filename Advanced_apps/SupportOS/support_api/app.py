"""FastAPI routes for the SupportOS frontend."""

from __future__ import annotations

import concurrent.futures
import hmac
import logging
import os
import re
import threading
from collections.abc import Callable, Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage
from langgraph.types import Command

from . import __version__
from .contracts import FeedbackPayload, MessagePayload, NotesPayload, ReviewPayload
from .errors import ApiError, RunCapacityError, TicketConflictError, UnauthorizedError
from .registry import TicketRecord, TicketRegistry
from .serialization import build_raw_state, build_snapshot
from .streaming import async_sse_bytes, encode_sse, iter_message_events

logger = logging.getLogger(__name__)
TicketLogger = Callable[[dict[str, Any], str], None]
DEFAULT_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
TRANSFER_MESSAGE = (
    "I have flagged this for our customer executive. A human agent will review "
    "your request and get back to you shortly. This ticket is now on hold."
)


def _origins(configured: list[str] | None) -> list[str]:
    if configured is not None:
        return configured
    from_env = os.environ.get("SUPPORTAI_CORS_ORIGINS")
    if from_env is not None:
        return [origin.strip() for origin in from_env.split(",") if origin.strip()]
    return DEFAULT_ORIGINS.copy()


def _origin_regex(configured: str | None) -> str | None:
    pattern = configured if configured is not None else os.environ.get("SUPPORTAI_CORS_ORIGIN_REGEX")
    if pattern is None or not pattern.strip():
        return None
    return re.compile(pattern.strip()).pattern


def _resolve_max_concurrent_runs(configured: int | None) -> int:
    if configured is not None:
        return configured
    raw = os.environ.get("SUPPORTAI_MAX_CONCURRENT_RUNS")
    if raw is None or not raw.strip():
        return 2
    try:
        value = int(raw.strip())
    except ValueError:
        return 2
    return value if value >= 1 else 2


def create_app(
    graph: Any,
    ticket_logger: TicketLogger,
    allowed_origins: list[str] | None = None,
    registry: TicketRegistry | None = None,
    supervisor_token: str | None = None,
    max_concurrent_runs: int | None = None,
    cors_origin_regex: str | None = None,
) -> FastAPI:
    """Build an isolated API around one supplied graph instance."""

    app = FastAPI(title="SupportOS API", version=__version__)
    tickets = registry or TicketRegistry()
    capacity = _resolve_max_concurrent_runs(max_concurrent_runs)
    graph_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=capacity, thread_name_prefix="supportos-graph"
    )
    run_semaphore = threading.BoundedSemaphore(capacity)
    expected_supervisor_token = supervisor_token or os.environ.get(
        "SUPPORTAI_SUPERVISOR_TOKEN"
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins(allowed_origins),
        allow_origin_regex=_origin_regex(cors_origin_regex),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, error: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=error.status_code,
            content={"error": {"code": error.code, "message": error.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Please check the request fields and try again.",
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, error: Exception) -> JSONResponse:
        logger.exception("Unhandled SupportOS API error", exc_info=error)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "The support service could not complete this request.",
                }
            },
        )

    def require_supervisor(request: Request) -> None:
        if not expected_supervisor_token:
            raise UnauthorizedError()
        provided = request.headers.get("Authorization", "")
        expected = f"Bearer {expected_supervisor_token}"
        if not hmac.compare_digest(
            provided.encode("utf-8"), expected.encode("utf-8")
        ):
            raise UnauthorizedError()

    def config_for(ticket_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": ticket_id}}

    def snapshot_for(
        ticket: TicketRecord, include_supervisor_notes: bool = False
    ) -> dict[str, Any]:
        return build_snapshot(
            ticket,
            graph.get_state(config_for(ticket.id)),
            include_supervisor_notes=include_supervisor_notes,
        )

    def review_pending(ticket_id: str) -> bool:
        state = graph.get_state(config_for(ticket_id))
        return state is not None and "human_review" in (state.next or ())

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/api/tickets")
    def create_ticket() -> dict[str, Any]:
        ticket = tickets.create()
        return snapshot_for(ticket)

    @app.get("/api/tickets/{ticket_id}")
    def get_ticket(ticket_id: str) -> dict[str, Any]:
        return snapshot_for(tickets.require(ticket_id))

    @app.get("/api/tickets/{ticket_id}/raw-state")
    def get_raw_state(ticket_id: str, request: Request) -> dict[str, Any]:
        require_supervisor(request)
        ticket = tickets.require(ticket_id)
        return build_raw_state(
            graph.get_state(config_for(ticket_id)),
            supervisor_notes=ticket.supervisor_notes,
        )

    @app.post("/api/tickets/{ticket_id}/messages")
    async def send_message(ticket_id: str, payload: MessagePayload) -> StreamingResponse:
        ticket = tickets.require(ticket_id)
        if not tickets.try_acquire_execution(ticket_id):
            raise TicketConflictError(
                "ticket_run_in_progress",
                "Another run is already in progress for this ticket.",
            )
        try:
            ticket = tickets.require(ticket_id)
            if ticket.resolved:
                raise TicketConflictError("ticket_resolved", "This ticket is already resolved.")
            if review_pending(ticket_id):
                raise TicketConflictError(
                    "review_pending",
                    "This ticket is waiting for human review.",
                )
        except Exception:
            tickets.release_execution(ticket_id)
            raise

        if not run_semaphore.acquire(blocking=False):
            tickets.release_execution(ticket_id)
            raise RunCapacityError()

        released = False
        release_lock = threading.Lock()

        def release_admission() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            try:
                tickets.release_execution(ticket_id)
            finally:
                run_semaphore.release()

        def produce(stop_event) -> Iterator[bytes]:
            events = iter_message_events(
                graph,
                ticket,
                payload.message,
                lambda state: build_snapshot(tickets.require(ticket.id), state),
                channel=payload.channel,
            )
            for event in events:
                if stop_event.is_set():
                    break
                yield encode_sse(event)

        try:
            return StreamingResponse(
                async_sse_bytes(
                    produce,
                    on_done=release_admission,
                    executor=graph_executor,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        except Exception:
            release_admission()
            raise

    @app.post("/api/tickets/{ticket_id}/resolve")
    def resolve_ticket(ticket_id: str) -> dict[str, Any]:
        with tickets.execution_lock(ticket_id), tickets.lifecycle_lock(ticket_id):
            if review_pending(ticket_id):
                raise TicketConflictError(
                    "review_pending",
                    "Resolve this ticket after human review is complete.",
                )
            ticket = tickets.resolve(ticket_id)
            # Log every resolved ticket (masked state), not only tickets that
            # later receive feedback. Best-effort: logging must never break
            # resolution; save_ticket_log dedupes by ticket_id on re-log.
            try:
                state = graph.get_state(config_for(ticket_id))
                final_data = state.values.copy() if state is not None else {}
                ticket_logger(final_data, ticket_id)
            except Exception:
                pass
            return snapshot_for(ticket)

    @app.post("/api/tickets/{ticket_id}/feedback")
    def submit_feedback(ticket_id: str, payload: FeedbackPayload) -> dict[str, Any]:
        with tickets.execution_lock(ticket_id), tickets.lifecycle_lock(ticket_id):
            ticket = tickets.require(ticket_id)
            if ticket.rating is not None:
                raise TicketConflictError(
                    "feedback_already_submitted",
                    "Feedback has already been submitted for this ticket.",
                )
            state = graph.get_state(config_for(ticket_id))
            final_data = state.values.copy() if state is not None else {}
            final_data["user_rating"] = payload.rating
            if payload.comment:
                final_data["user_feedback"] = payload.comment
            ticket_logger(final_data, ticket_id)
            ticket = tickets.submit_feedback(ticket_id, payload.rating, payload.comment)
            return build_snapshot(ticket, state)

    @app.post("/api/tickets/{ticket_id}/escalate")
    def escalate_ticket(ticket_id: str) -> dict[str, Any]:
        with tickets.execution_lock(ticket_id), tickets.lifecycle_lock(ticket_id):
            ticket = tickets.require(ticket_id)
            if ticket.resolved:
                raise TicketConflictError("ticket_resolved", "This ticket is already resolved.")
            if review_pending(ticket_id):
                raise TicketConflictError(
                    "review_pending",
                    "This ticket is already waiting for human review.",
                )
            graph.update_state(
                config_for(ticket_id),
                {
                    "requires_human_approval": True,
                    "escalation_notes": "Customer requested a human representative.",
                    "is_approved": False,
                    "resolution": TRANSFER_MESSAGE,
                    "messages": [AIMessage(content=TRANSFER_MESSAGE)],
                },
                as_node="escalation",
            )
            graph.invoke(None, config_for(ticket_id))
            return snapshot_for(ticket)

    @app.post("/api/tickets/{ticket_id}/supervisor-notes")
    def save_notes(
        ticket_id: str, payload: NotesPayload, request: Request
    ) -> dict[str, Any]:
        require_supervisor(request)
        with tickets.execution_lock(ticket_id):
            ticket = tickets.save_supervisor_notes(ticket_id, payload.notes)
            return snapshot_for(ticket, include_supervisor_notes=True)

    @app.post("/api/tickets/{ticket_id}/review")
    def review_ticket(
        ticket_id: str, payload: ReviewPayload, request: Request
    ) -> dict[str, Any]:
        require_supervisor(request)
        with tickets.execution_lock(ticket_id), tickets.lifecycle_lock(ticket_id):
            ticket = tickets.require(ticket_id)
            if ticket.resolved:
                raise TicketConflictError("ticket_resolved", "This ticket is already resolved.")
            if not review_pending(ticket_id):
                raise TicketConflictError(
                    "review_not_pending",
                    "This ticket is not waiting for human review.",
                )
            graph.invoke(
                Command(resume={"approved": payload.approved, "comment": payload.comment}),
                config_for(ticket_id),
            )
            return snapshot_for(ticket, include_supervisor_notes=True)

    return app
