from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

from support_api.app import create_app
from support_api.registry import TicketRegistry
from tests.ui_api.fakes import FakeGraph, make_state


def make_client(
    graph: FakeGraph | None = None,
    *,
    origins: list[str] | None = None,
) -> tuple[TestClient, TicketRegistry]:
    registry = TicketRegistry()
    app = create_app(
        graph or FakeGraph(state=make_state({})),
        lambda state, ticket_id: None,
        allowed_origins=origins or ["http://localhost:3000"],
        registry=registry,
    )
    return TestClient(app), registry


def test_health_reports_only_api_health() -> None:
    client, _ = make_client()

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "1.0.0"}


def test_create_and_get_ticket_return_an_empty_snapshot() -> None:
    client, _ = make_client()

    created = client.post("/api/tickets")

    assert created.status_code == 200
    snapshot = created.json()
    assert snapshot["ticket"]["status"] == "active"
    assert snapshot["messages"] == []
    assert snapshot["intelligence"]["intent"] is None
    fetched = client.get(f"/api/tickets/{snapshot['ticket']['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == snapshot


def test_unknown_ticket_has_a_safe_consistent_error() -> None:
    client, _ = make_client()

    response = client.get("/api/tickets/not-a-uuid")

    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "unknown_ticket", "message": "Ticket not found."}
    }


def test_message_validation_rejects_empty_and_overlong_input() -> None:
    client, _ = make_client()
    ticket_id = client.post("/api/tickets").json()["ticket"]["id"]

    empty = client.post(f"/api/tickets/{ticket_id}/messages", json={"message": "   "})
    overlong = client.post(
        f"/api/tickets/{ticket_id}/messages",
        json={"message": "x" * 4001},
    )

    for response in (empty, overlong):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"
        assert "api_key" not in response.text


def test_message_endpoint_streams_sse_with_non_buffering_headers() -> None:
    graph = FakeGraph(
        chunks=[
            {
                "type": "messages",
                "data": (AIMessageChunk(content="Hello"), {"langgraph_node": "inquiry"}),
            }
        ]
    )
    client, _ = make_client(graph)
    ticket_id = client.post("/api/tickets").json()["ticket"]["id"]

    response = client.post(
        f"/api/tickets/{ticket_id}/messages",
        json={"message": "Question"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert "event: run_started" in response.text
    assert 'event: token\ndata: {"delta":"Hello"}' in response.text
    assert "event: snapshot" in response.text
    assert "event: run_completed" in response.text


def test_cors_allows_only_configured_origins() -> None:
    client, _ = make_client()

    allowed = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    rejected = client.get("/api/health", headers={"Origin": "https://evil.example"})

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in rejected.headers


def test_cors_origin_regex_allows_matching_preview_origins_only() -> None:
    app = create_app(
        FakeGraph(state=make_state({})),
        lambda state, ticket_id: None,
        allowed_origins=[],
        cors_origin_regex=r"^https://supportos(-[a-z0-9]+-support-core-ai)?\.vercel\.app$",
    )
    client = TestClient(app)

    allowed = client.get(
        "/api/health",
        headers={"Origin": "https://supportos-abc123-support-core-ai.vercel.app"},
    )
    rejected = client.get(
        "/api/health",
        headers={"Origin": "https://supportos-abc123-evil.vercel.app"},
    )
    evil = client.get(
        "/api/health",
        headers={"Origin": "https://supportos-evil.vercel.app"},
    )
    plain = client.get(
        "/api/health",
        headers={"Origin": "https://supportos.vercel.app"},
    )

    assert allowed.headers["access-control-allow-origin"] == (
        "https://supportos-abc123-support-core-ai.vercel.app"
    )
    assert "access-control-allow-origin" not in rejected.headers
    assert "access-control-allow-origin" not in evil.headers
    # Bare supportsos.vercel.app matches the optional group (no team segment);
    # production aliases are exact-list entries, not regex matches — see
    # deployed SUPPORTAI_CORS_ORIGINS in the runbook. Hashed previews must
    # carry -support-core-ai, which the checks above enforce.
    assert plain.headers["access-control-allow-origin"] == (
        "https://supportos.vercel.app"
    )
