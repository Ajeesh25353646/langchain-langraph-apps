from fastapi.testclient import TestClient

from support_api.app import create_app
from support_api.registry import TicketRegistry
from tests.ui_api.fakes import FakeGraph, make_state

AUTH_HEADERS = {"Authorization": "Bearer test-token"}
WRONG_HEADERS = {"Authorization": "Bearer wrong-token"}
UNAUTHORIZED_BODY = {
    "error": {
        "code": "supervisor_unauthorized",
        "message": "Supervisor authorization is required.",
    }
}


def make_client(
    supervisor_token: str | None = "test-token",
) -> tuple[TestClient, FakeGraph, TicketRegistry, str]:
    graph = FakeGraph(state=make_state({}, next_nodes=("human_review",)))
    registry = TicketRegistry()
    app = create_app(
        graph,
        lambda state, ticket_id: None,
        registry=registry,
        supervisor_token=supervisor_token,
    )
    client = TestClient(app)
    ticket_id = client.post("/api/tickets").json()["ticket"]["id"]
    return client, graph, registry, ticket_id


def call_supervisor_routes(
    client: TestClient, ticket_id: str, headers: dict[str, str] | None
) -> list:
    return [
        client.get(f"/api/tickets/{ticket_id}/raw-state", headers=headers),
        client.post(
            f"/api/tickets/{ticket_id}/supervisor-notes",
            json={"notes": "Check the payment receipt"},
            headers=headers,
        ),
        client.post(
            f"/api/tickets/{ticket_id}/review",
            json={"approved": True, "comment": "Verified"},
            headers=headers,
        ),
    ]


def assert_unauthorized(responses: list) -> None:
    for response in responses:
        assert response.status_code == 401
        assert response.json() == UNAUTHORIZED_BODY


def assert_not_mutated(graph: FakeGraph, registry: TicketRegistry, ticket_id: str) -> None:
    assert registry.require(ticket_id).supervisor_notes is None
    assert graph.invoke_calls == []
    assert graph.update_calls == []
    assert graph.state.values == {}
    assert graph.state.next == ("human_review",)


def test_supervisor_routes_reject_missing_and_wrong_tokens() -> None:
    client, graph, registry, ticket_id = make_client()

    assert_unauthorized(call_supervisor_routes(client, ticket_id, None))
    assert_unauthorized(call_supervisor_routes(client, ticket_id, WRONG_HEADERS))
    assert_not_mutated(graph, registry, ticket_id)


def test_supervisor_routes_fail_closed_when_token_unset(monkeypatch) -> None:
    monkeypatch.delenv("SUPPORTAI_SUPERVISOR_TOKEN", raising=False)
    client, graph, registry, ticket_id = make_client(supervisor_token=None)

    assert_unauthorized(call_supervisor_routes(client, ticket_id, AUTH_HEADERS))
    assert_unauthorized(call_supervisor_routes(client, ticket_id, None))
    assert_not_mutated(graph, registry, ticket_id)


def test_supervisor_routes_accept_bearer_token() -> None:
    client, graph, registry, ticket_id = make_client()

    raw_state = client.get(
        f"/api/tickets/{ticket_id}/raw-state", headers=AUTH_HEADERS
    )
    assert raw_state.status_code == 200

    notes = client.post(
        f"/api/tickets/{ticket_id}/supervisor-notes",
        json={"notes": "Check the payment receipt"},
        headers=AUTH_HEADERS,
    )
    assert notes.status_code == 200
    assert notes.json()["orchestration"]["supervisorNotes"] == "Check the payment receipt"
    assert registry.require(ticket_id).supervisor_notes == "Check the payment receipt"

    review = client.post(
        f"/api/tickets/{ticket_id}/review",
        json={"approved": True, "comment": "Verified"},
        headers=AUTH_HEADERS,
    )
    assert review.status_code == 200
    assert review.json()["orchestration"]["awaitingReview"] is False
    assert len(graph.invoke_calls) == 1


def test_supervisor_notes_not_leaked_through_unauthenticated_snapshot() -> None:
    client, graph, registry, ticket_id = make_client()

    notes = client.post(
        f"/api/tickets/{ticket_id}/supervisor-notes",
        json={"notes": "Check the payment receipt"},
        headers=AUTH_HEADERS,
    )
    assert notes.status_code == 200
    # Gated notes response retains the note.
    assert notes.json()["orchestration"]["supervisorNotes"] == "Check the payment receipt"

    # Unauthenticated GET snapshot must not leak supervisor notes
    # (null keeps the frontend shape: supervisorNotes: string | null).
    fetched = client.get(f"/api/tickets/{ticket_id}")
    assert fetched.status_code == 200
    assert fetched.json()["orchestration"].get("supervisorNotes") is None
    assert "Check the payment receipt" not in fetched.text

    # Raw-state endpoint is gated and still includes notes there.
    raw_state = client.get(
        f"/api/tickets/{ticket_id}/raw-state", headers=AUTH_HEADERS
    )
    assert raw_state.status_code == 200
    assert raw_state.json()["supervisor_notes"] == "Check the payment receipt"

    # Gated review response also retains notes.
    review = client.post(
        f"/api/tickets/{ticket_id}/review",
        json={"approved": True, "comment": "Verified"},
        headers=AUTH_HEADERS,
    )
    assert review.status_code == 200
    assert review.json()["orchestration"]["supervisorNotes"] == "Check the payment receipt"

    # Unauthenticated snapshot after review still must not leak.
    fetched_after = client.get(f"/api/tickets/{ticket_id}")
    assert fetched_after.json()["orchestration"].get("supervisorNotes") is None

    # Wrong token still 401 and does not mutate notes.
    wrong = client.post(
        f"/api/tickets/{ticket_id}/supervisor-notes",
        json={"notes": "evil overwrite"},
        headers=WRONG_HEADERS,
    )
    assert wrong.status_code == 401
    assert registry.require(ticket_id).supervisor_notes == "Check the payment receipt"


def test_customer_routes_do_not_require_supervisor_token() -> None:
    client, _, _, ticket_id = make_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "1.0.0"}

    created = client.post("/api/tickets")
    assert created.status_code == 200
    assert created.json()["ticket"]["id"] != ticket_id

    fetched = client.get(f"/api/tickets/{ticket_id}")
    assert fetched.status_code == 200
    assert fetched.json()["ticket"]["id"] == ticket_id
