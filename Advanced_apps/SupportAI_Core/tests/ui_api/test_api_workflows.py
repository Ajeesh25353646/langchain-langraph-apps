import json

from fastapi.testclient import TestClient
from langgraph.types import Command

from support_api.app import create_app
from support_api.registry import TicketRegistry
from tests.ui_api.fakes import FakeGraph, make_state


class RecordingLogger:
    def __init__(self) -> None:
        self.calls: list[tuple[dict, str]] = []

    def __call__(self, state: dict, ticket_id: str) -> None:
        self.calls.append((state, ticket_id))


def make_workflow_client(
    graph: FakeGraph,
) -> tuple[TestClient, TicketRegistry, RecordingLogger]:
    registry = TicketRegistry()
    logger = RecordingLogger()
    app = create_app(graph, logger, registry=registry)
    return TestClient(app), registry, logger


def create_ticket(client: TestClient) -> str:
    return client.post("/api/tickets").json()["ticket"]["id"]


def test_resolution_survives_a_fresh_snapshot_read() -> None:
    client, _, _ = make_workflow_client(FakeGraph())
    ticket_id = create_ticket(client)

    resolved = client.post(f"/api/tickets/{ticket_id}/resolve")
    fetched = client.get(f"/api/tickets/{ticket_id}")

    assert resolved.status_code == 200
    assert resolved.json()["ticket"]["status"] == "resolved"
    assert fetched.json()["ticket"]["isResolved"] is True


def test_feedback_logs_a_copy_once_and_rejects_duplicates() -> None:
    graph = FakeGraph()
    client, _, logger = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    response = client.post(
        f"/api/tickets/{ticket_id}/feedback",
        json={"rating": "thumbs_down", "comment": "  Too slow  "},
    )
    duplicate = client.post(
        f"/api/tickets/{ticket_id}/feedback",
        json={"rating": "thumbs_up"},
    )

    assert response.status_code == 200
    assert response.json()["ticket"]["feedbackSubmitted"] is True
    assert len(logger.calls) == 1
    logged_state, logged_id = logger.calls[0]
    assert logged_id == ticket_id
    assert logged_state["user_rating"] == "thumbs_down"
    assert logged_state["user_feedback"] == "Too slow"
    assert "user_rating" not in graph.state.values
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "feedback_already_submitted"
    assert len(logger.calls) == 1


def test_escalation_and_notes_use_the_existing_state_updates() -> None:
    graph = FakeGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    escalated = client.post(f"/api/tickets/{ticket_id}/escalate")
    notes = client.post(
        f"/api/tickets/{ticket_id}/supervisor-notes",
        json={"notes": "  Check the payment receipt  "},
    )

    assert escalated.status_code == 200
    assert escalated.json()["intelligence"]["intent"] == "technical_issue"
    assert notes.status_code == 200
    expected_config = {"configurable": {"thread_id": ticket_id}}
    assert graph.update_calls[0] == (
        expected_config,
        {"intent": "technical_issue"},
        "triage",
    )
    assert graph.update_calls[1] == (
        expected_config,
        {"supervisor_notes": "Check the payment receipt"},
        None,
    )


def test_review_resumes_the_same_thread_with_command() -> None:
    graph = FakeGraph(
        state=make_state(
            next_nodes=("human_review",),
            escalation_notes="Refund exceeds the autonomous limit.",
        )
    )
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    response = client.post(
        f"/api/tickets/{ticket_id}/review",
        json={"approved": True, "comment": "Verified"},
    )

    assert response.status_code == 200
    assert response.json()["orchestration"]["awaitingReview"] is False
    assert len(graph.invoke_calls) == 1
    command, config = graph.invoke_calls[0]
    assert isinstance(command, Command)
    assert command.resume == {"approved": True, "comment": "Verified"}
    assert config == {"configurable": {"thread_id": ticket_id}}


def test_review_without_interrupt_returns_conflict_without_invoking() -> None:
    graph = FakeGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    response = client.post(
        f"/api/tickets/{ticket_id}/review",
        json={"approved": False, "comment": "No"},
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "review_not_pending"
    assert graph.invoke_calls == []


def test_escalation_during_review_is_a_safe_conflict() -> None:
    graph = FakeGraph(state=make_state(next_nodes=("human_review",)))
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    response = client.post(f"/api/tickets/{ticket_id}/escalate")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "review_pending"
    assert graph.update_calls == []


def test_raw_state_is_allowlisted_and_redacted() -> None:
    graph = FakeGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    response = client.get(f"/api/tickets/{ticket_id}/raw-state")

    assert response.status_code == 200
    raw = response.json()
    assert raw["intent"] == "refund"
    assert raw["messages"][0]["content"] == "[NAME] needs help"
    assert "api_key" not in raw
    assert "must-never-leave-the-server" not in json.dumps(raw)
