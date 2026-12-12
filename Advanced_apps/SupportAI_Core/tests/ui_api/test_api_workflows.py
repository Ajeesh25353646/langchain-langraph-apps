import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from langgraph.types import Command

from support_api.app import create_app
from support_api.registry import TicketRegistry
from tests.ui_api.fakes import BlockingFakeGraph, FakeGraph, make_state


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
    app = create_app(graph, logger, registry=registry, supervisor_token="test-token")
    client = TestClient(app, headers={"Authorization": "Bearer test-token"})
    return client, registry, logger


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
    assert escalated.json()["orchestration"]["awaitingReview"] is True
    assert escalated.json()["ticket"]["status"] == "review"
    assert notes.status_code == 200
    expected_config = {"configurable": {"thread_id": ticket_id}}
    transfer = (
        "I have flagged this for our customer executive. A human agent will review "
        "your request and get back to you shortly. This ticket is now on hold."
    )
    update_config, update_values, update_node = graph.update_calls[0]
    assert update_config == expected_config
    assert update_node == "escalation"
    assert update_values["requires_human_approval"] is True
    assert update_values["is_approved"] is False
    assert update_values["escalation_notes"] == "Customer requested a human representative."
    assert update_values["resolution"] == transfer
    assert [message.content for message in update_values["messages"]] == [transfer]
    assert graph.invoke_calls == [(None, expected_config)]
    # Notes are presentation metadata: saving them must not call
    # graph.update_state, which can clear a pending human_review interrupt
    # on a real LangGraph thread.
    assert len(graph.update_calls) == 1
    assert notes.json()["orchestration"]["supervisorNotes"] == "Check the payment receipt"


def test_resolution_during_review_is_a_safe_conflict() -> None:
    graph = FakeGraph(state=make_state(next_nodes=("human_review",)))
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    response = client.post(f"/api/tickets/{ticket_id}/resolve")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "review_pending"
    assert client.get(f"/api/tickets/{ticket_id}").json()["ticket"]["isResolved"] is False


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


def test_escalation_after_resolution_is_safe_conflict() -> None:
    graph = FakeGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)
    assert client.post(f"/api/tickets/{ticket_id}/resolve").status_code == 200

    response = client.post(f"/api/tickets/{ticket_id}/escalate")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "ticket_resolved"
    assert graph.update_calls == []
    assert graph.invoke_calls == []


def test_saving_notes_preserves_pending_review_on_real_graph() -> None:
    """Real-LangGraph seam: notes must not clear a pending interrupt."""
    from typing import Annotated, TypedDict

    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.types import interrupt

    class MiniState(TypedDict, total=False):
        messages: Annotated[list, add_messages]
        requires_human_approval: bool
        escalation_notes: str
        supervisor_notes: str
        resolution: str
        is_approved: bool

    def escalation(_state: MiniState) -> dict:
        return {}

    def human_review(state: MiniState) -> dict:
        if state.get("requires_human_approval"):
            result = interrupt({"type": "human_approval"})
            return {
                "requires_human_approval": False,
                "is_approved": bool(result.get("approved")),
            }
        return {}

    def respond(state: MiniState) -> dict:
        return {"messages": [AIMessage(content=state.get("resolution") or "done")]}

    workflow = StateGraph(MiniState)
    workflow.add_node("escalation", escalation)
    workflow.add_node("human_review", human_review)
    workflow.add_node("respond", respond)
    workflow.add_edge(START, "escalation")
    workflow.add_edge("escalation", "human_review")
    workflow.add_edge("human_review", "respond")
    workflow.add_edge("respond", END)
    graph = workflow.compile(checkpointer=MemorySaver())

    registry = TicketRegistry()
    app = create_app(
        graph, RecordingLogger(), registry=registry, supervisor_token="test-token"
    )
    client = TestClient(app, headers={"Authorization": "Bearer test-token"})
    ticket_id = create_ticket(client)
    graph.invoke(
        {"messages": [HumanMessage(content="Please connect me to a human")]},
        {"configurable": {"thread_id": ticket_id}},
    )

    escalated = client.post(f"/api/tickets/{ticket_id}/escalate")
    assert escalated.status_code == 200
    assert escalated.json()["orchestration"]["awaitingReview"] is True

    notes = client.post(
        f"/api/tickets/{ticket_id}/supervisor-notes",
        json={"notes": "Customer is frustrated, priority pickup"},
    )
    assert notes.status_code == 200
    assert notes.json()["orchestration"]["supervisorNotes"] == "Customer is frustrated, priority pickup"
    assert notes.json()["orchestration"]["awaitingReview"] is True

    reviewed = client.post(
        f"/api/tickets/{ticket_id}/review",
        json={"approved": True, "comment": "Taking over"},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["orchestration"]["awaitingReview"] is False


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


def test_concurrent_feedback_logs_once_and_returns_one_conflict() -> None:
    class BlockingLogger(RecordingLogger):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()

        def __call__(self, state: dict, ticket_id: str) -> None:
            self.calls.append((state, ticket_id))
            self.entered.set()
            assert self.release.wait(1)

    graph = FakeGraph()
    registry = TicketRegistry()
    logger = BlockingLogger()
    client = TestClient(create_app(graph, logger, registry=registry))
    ticket_id = create_ticket(client)

    def submit() -> int:
        return client.post(
            f"/api/tickets/{ticket_id}/feedback",
            json={"rating": "thumbs_down", "comment": "Too slow"},
        ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit)
        assert logger.entered.wait(1)
        second = pool.submit(submit)
        time.sleep(0.05)
        logger.release.set()
        statuses = sorted([first.result(timeout=2), second.result(timeout=2)])

    assert statuses == [200, 409]
    assert len(logger.calls) == 1


def test_concurrent_review_resumes_once_and_returns_one_conflict() -> None:
    class BlockingReviewGraph(FakeGraph):
        def __init__(self) -> None:
            super().__init__(state=make_state(next_nodes=("human_review",)))
            self.entered = threading.Event()
            self.release = threading.Event()

        def invoke(self, command: Command, config: dict) -> dict:
            self.invoke_calls.append((command, config))
            self.entered.set()
            assert self.release.wait(1)
            self.state.values["is_approved"] = command.resume["approved"]
            self.state.next = ()
            return self.state.values

    graph = BlockingReviewGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    def review() -> int:
        return client.post(
            f"/api/tickets/{ticket_id}/review",
            json={"approved": True, "comment": "Verified"},
        ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(review)
        assert graph.entered.wait(1)
        second = pool.submit(review)
        time.sleep(0.05)
        graph.release.set()
        statuses = sorted([first.result(timeout=2), second.result(timeout=2)])

    assert statuses == [200, 409]
    assert len(graph.invoke_calls) == 1


def test_message_after_resolution_is_safe_conflict() -> None:
    graph = FakeGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)
    assert client.post(f"/api/tickets/{ticket_id}/resolve").status_code == 200

    response = client.post(f"/api/tickets/{ticket_id}/messages", json={"message": "Hello"})

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "ticket_resolved"
    assert graph.stream_calls == []


def test_message_after_resolution_race_is_safe_conflict() -> None:
    class RacingRegistry(TicketRegistry):
        def try_acquire_execution(self, ticket_id: str) -> bool:
            acquired = super().try_acquire_execution(ticket_id)
            if acquired:
                # Simulates a resolve landing between the handler's first
                # require() and execution admission.
                self.resolve(ticket_id)
            return acquired

    graph = FakeGraph()
    registry = RacingRegistry()
    client = TestClient(create_app(graph, RecordingLogger(), registry=registry))
    ticket_id = create_ticket(client)

    response = client.post(f"/api/tickets/{ticket_id}/messages", json={"message": "Hello"})

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "ticket_resolved"
    assert graph.stream_calls == []


def test_message_during_pending_review_is_safe_conflict() -> None:
    graph = FakeGraph(state=make_state(next_nodes=("human_review",)))
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    response = client.post(f"/api/tickets/{ticket_id}/messages", json={"message": "Hello"})

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "review_pending"
    assert graph.stream_calls == []


def test_second_message_while_run_active_is_safe_conflict() -> None:
    graph = BlockingFakeGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            lambda: client.post(f"/api/tickets/{ticket_id}/messages", json={"message": "First"})
        )
        assert graph.entered.wait(1)
        second = client.post(f"/api/tickets/{ticket_id}/messages", json={"message": "Second"})
        graph.release.set()
        first_status = first.result(timeout=5).status_code

    assert first_status == 200
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "ticket_run_in_progress"
    assert len(graph.stream_calls) == 1


def test_resolve_waits_for_active_message_run() -> None:
    graph = BlockingFakeGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    with ThreadPoolExecutor(max_workers=2) as pool:
        message = pool.submit(
            lambda: client.post(f"/api/tickets/{ticket_id}/messages", json={"message": "First"})
        )
        assert graph.entered.wait(1)
        resolve = pool.submit(lambda: client.post(f"/api/tickets/{ticket_id}/resolve"))
        time.sleep(0.05)
        assert not resolve.done()
        graph.release.set()
        assert message.result(timeout=5).status_code == 200
        assert resolve.result(timeout=5).status_code == 200


def test_notes_wait_for_active_message_run() -> None:
    graph = BlockingFakeGraph()
    client, _, _ = make_workflow_client(graph)
    ticket_id = create_ticket(client)

    with ThreadPoolExecutor(max_workers=2) as pool:
        message = pool.submit(
            lambda: client.post(f"/api/tickets/{ticket_id}/messages", json={"message": "First"})
        )
        assert graph.entered.wait(1)
        notes = pool.submit(
            lambda: client.post(
                f"/api/tickets/{ticket_id}/supervisor-notes", json={"notes": "Check receipt"}
            )
        )
        time.sleep(0.05)
        assert not notes.done()
        graph.release.set()
        assert message.result(timeout=5).status_code == 200
        assert notes.result(timeout=5).status_code == 200
