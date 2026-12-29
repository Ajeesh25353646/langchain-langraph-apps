import asyncio
import json

import httpx
import pytest

from voice.brain import (
    BRAIN_UNAVAILABLE_TEXT,
    REVIEW_LOCKED_TEXT,
    REVIEW_PENDING_TEXT,
    RUN_BUSY_TEXT,
    TICKET_RESOLVED_TEXT,
    SupportOSBrain,
    SupportOSBrainError,
    spoken_text,
)


def sse(events: list[tuple[str, dict]]) -> bytes:
    return "".join(
        f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events
    ).encode()


def make_brain(handler) -> SupportOSBrain:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return SupportOSBrain("http://brain.test", client=client)


def test_spoken_text_strips_markdown() -> None:
    assert spoken_text("**Sorry**  about that.\n\nSee [policy](http://x).") == (
        "Sorry about that. See policy."
    )
    assert spoken_text("Plain text.") == "Plain text."


def test_create_ticket_returns_id_and_reports_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/api/tickets"
        return httpx.Response(200, json={"ticket": {"id": "ticket-123"}})

    async def run() -> None:
        brain = make_brain(handler)
        assert await brain.create_ticket() == "ticket-123"
        await brain.aclose()

    asyncio.run(run())

    def failing(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    async def run_fail() -> None:
        brain = make_brain(failing)
        with pytest.raises(SupportOSBrainError, match="unreachable"):
            await brain.create_ticket()
        await brain.aclose()

    asyncio.run(run_fail())


def test_respond_complete_uses_run_completed_answer() -> None:
    body = sse(
        [
            ("run_started", {"ticketId": "t1", "runId": "r1"}),
            ("token", {"delta": "Hello "}),
            ("token", {"delta": "world."}),
            ("snapshot", {"snapshot": {"messages": []}}),
            ("run_completed", {"ticketId": "t1", "runId": "r1", "status": "complete", "answer": "Hello world."}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/tickets/t1/messages"
        assert json.loads(request.content) == {"message": "hi there", "channel": "voice"}
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    async def run() -> None:
        brain = make_brain(handler)
        reply = await brain.respond("t1", "hi there")
        assert reply.text == "Hello world."
        assert reply.status == "complete"
        await brain.aclose()

    asyncio.run(run())


def test_respond_tokens_used_when_answer_missing() -> None:
    body = sse(
        [
            ("token", {"delta": "Token "}),
            ("token", {"delta": "only."}),
            ("run_completed", {"status": "complete", "answer": ""}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    async def run() -> None:
        brain = make_brain(handler)
        reply = await brain.respond("t1", "hi")
        assert reply == reply.__class__(text="Token only.", status="complete")
        await brain.aclose()

    asyncio.run(run())


def test_respond_review_speaks_snapshot_transfer_message() -> None:
    transfer = "I have flagged this for our customer executive."
    body = sse(
        [
            ("node", {"node": "human_review", "status": "review"}),
            (
                "snapshot",
                {
                    "snapshot": {
                        "messages": [
                            {"id": "m1", "role": "user", "content": "refund please"},
                            {"id": "m2", "role": "assistant", "content": transfer},
                        ]
                    }
                },
            ),
            ("run_completed", {"status": "review", "answer": ""}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    async def run() -> None:
        brain = make_brain(handler)
        reply = await brain.respond("t1", "refund please")
        assert reply.status == "review"
        assert reply.text == transfer
        await brain.aclose()

    asyncio.run(run())


def test_respond_review_without_snapshot_uses_fallback_line() -> None:
    body = sse([("run_completed", {"status": "review", "answer": ""})])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    async def run() -> None:
        brain = make_brain(handler)
        reply = await brain.respond("t1", "refund please")
        assert reply == reply.__class__(text=REVIEW_PENDING_TEXT, status="review")
        await brain.aclose()

    asyncio.run(run())


def test_respond_handles_ticket_conflicts() -> None:
    cases = {
        "review_pending": (REVIEW_LOCKED_TEXT, "review"),
        "ticket_resolved": (TICKET_RESOLVED_TEXT, "error"),
    }
    for code, expected in cases.items():
        def handler(request: httpx.Request, code=code) -> httpx.Response:
            return httpx.Response(409, json={"error": {"code": code, "message": "x"}})

        async def run() -> None:
            brain = make_brain(handler)
            reply = await brain.respond("t1", "hi")
            assert (reply.text, reply.status) == expected
            await brain.aclose()

        asyncio.run(run())


def test_respond_network_error_degrades_gracefully() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    async def run() -> None:
        brain = make_brain(handler)
        reply = await brain.respond("t1", "hi")
        assert reply.text == BRAIN_UNAVAILABLE_TEXT
        assert reply.status == "error"
        await brain.aclose()

    asyncio.run(run())


def test_respond_retries_when_previous_run_is_active() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                409,
                json={
                    "error": {
                        "code": "ticket_run_in_progress",
                        "message": "Another run is already in progress for this ticket.",
                    }
                },
            )
        body = sse(
            [
                ("run_started", {"ticketId": "t1", "runId": "r2"}),
                ("token", {"delta": "Recovered answer."}),
                ("run_completed", {"status": "complete", "answer": "Recovered answer."}),
            ]
        )
        return httpx.Response(200, content=body)

    async def run() -> None:
        brain = make_brain(handler)
        reply = await brain.respond("t1", "hi")
        assert reply.text == "Recovered answer."
        assert reply.status == "complete"
        assert calls == 2
        await brain.aclose()

    asyncio.run(run())


def test_respond_reports_busy_only_after_conflict_timeout() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            409,
            json={
                "error": {
                    "code": "ticket_run_in_progress",
                    "message": "Another run is already in progress for this ticket.",
                }
            },
        )

    async def run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        brain = SupportOSBrain(
            "http://brain.test",
            client=client,
            conflict_timeout_seconds=0.05,
            conflict_retry_seconds=0.01,
        )
        reply = await brain.respond("t1", "hi")
        assert reply.text == RUN_BUSY_TEXT
        assert reply.status == "error"
        assert calls >= 1
        await brain.aclose()

    asyncio.run(run())
