import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

import support_api.app as app_module
from support_api.app import create_app
from support_api.registry import TicketRegistry
from tests.ui_api.fakes import BlockingFakeGraph, FakeGraph


class RecordingLogger:
    def __call__(self, state: dict, ticket_id: str) -> None:
        pass


def make_capacity_client(graph, raise_server_exceptions: bool = True, **kwargs):
    registry = TicketRegistry()
    app = create_app(graph, RecordingLogger(), registry=registry, **kwargs)
    return TestClient(app, raise_server_exceptions=raise_server_exceptions), registry


def create_ticket(client: TestClient) -> str:
    return client.post("/api/tickets").json()["ticket"]["id"]


def post_message(client: TestClient, ticket_id: str, message: str = "Hello"):
    return client.post(
        f"/api/tickets/{ticket_id}/messages", json={"message": message}
    )


def test_second_ticket_gets_429_while_first_run_blocks_then_can_run() -> None:
    graph = BlockingFakeGraph()
    client, _ = make_capacity_client(graph, max_concurrent_runs=1)
    ticket_a = create_ticket(client)
    ticket_b = create_ticket(client)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(lambda: post_message(client, ticket_a, "First"))
        assert graph.entered.wait(1)

        started = time.monotonic()
        second = post_message(client, ticket_b, "Second")
        elapsed = time.monotonic() - started

        assert second.status_code == 429
        assert second.json()["error"]["code"] == "run_capacity_exceeded"
        assert second.json()["error"]["message"] == (
            "Support is busy right now. Please try again in a moment."
        )
        assert elapsed < 1

        graph.release.set()
        assert first.result(timeout=5).status_code == 200

    # Capacity was released, so ticket B can run to completion now.
    third = post_message(client, ticket_b, "Second retry")
    assert third.status_code == 200
    assert "run_completed" in third.text


def test_capacity_is_released_exactly_once_and_reusable_after_completion() -> None:
    graph = FakeGraph()
    client, _ = make_capacity_client(graph, max_concurrent_runs=1)
    ticket_a = create_ticket(client)
    ticket_b = create_ticket(client)

    for ticket_id in (ticket_a, ticket_b, ticket_a, ticket_b):
        response = post_message(client, ticket_id, "Hello")
        assert response.status_code == 200
        assert "run_completed" in response.text

    assert len(graph.stream_calls) == 4


def test_capacity_env_var_is_resolved_when_no_explicit_limit(monkeypatch) -> None:
    monkeypatch.setenv("SUPPORTAI_MAX_CONCURRENT_RUNS", "1")
    graph = BlockingFakeGraph()
    client, _ = make_capacity_client(graph)
    ticket_a = create_ticket(client)
    ticket_b = create_ticket(client)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(lambda: post_message(client, ticket_a, "First"))
        assert graph.entered.wait(1)
        second = post_message(client, ticket_b, "Second")
        graph.release.set()
        assert first.result(timeout=5).status_code == 200

    assert second.status_code == 429
    assert second.json()["error"]["code"] == "run_capacity_exceeded"
    assert post_message(client, ticket_b, "Retry").status_code == 200


def test_default_capacity_allows_two_runs_and_rejects_third(monkeypatch) -> None:
    monkeypatch.delenv("SUPPORTAI_MAX_CONCURRENT_RUNS", raising=False)
    graph = BlockingFakeGraph()
    client, _ = make_capacity_client(graph)
    ticket_a = create_ticket(client)
    ticket_b = create_ticket(client)
    ticket_c = create_ticket(client)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(lambda: post_message(client, ticket_a, "First"))
        second_pool = pool.submit(lambda: post_message(client, ticket_b, "Second"))
        assert graph.entered.wait(1)
        # Give the second stream a moment to enter the graph as well.
        deadline = time.monotonic() + 1
        while len(graph.stream_calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)

        third = post_message(client, ticket_c, "Third")

        assert third.status_code == 429
        assert third.json()["error"]["code"] == "run_capacity_exceeded"

        graph.release.set()
        assert first.result(timeout=5).status_code == 200
        assert second_pool.result(timeout=5).status_code == 200

    assert post_message(client, ticket_c, "Retry").status_code == 200


def test_validation_failure_after_admission_releases_capacity() -> None:
    graph = FakeGraph()
    client, _ = make_capacity_client(graph, max_concurrent_runs=1)
    ticket_id = create_ticket(client)
    assert client.post(f"/api/tickets/{ticket_id}/resolve").status_code == 200

    response = post_message(client, ticket_id, "Hello")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "ticket_resolved"

    other_id = create_ticket(client)
    assert post_message(client, other_id, "Hello").status_code == 200


def test_response_creation_failure_after_admission_releases_capacity_once(
    monkeypatch,
) -> None:
    graph = FakeGraph()
    client, _ = make_capacity_client(
        graph, raise_server_exceptions=False, max_concurrent_runs=1
    )
    ticket_id = create_ticket(client)

    real_streaming_response = app_module.StreamingResponse

    def failing_streaming_response(*args, **kwargs):
        raise RuntimeError("response creation failed")

    monkeypatch.setattr(app_module, "StreamingResponse", failing_streaming_response)
    failed = post_message(client, ticket_id, "Hello")
    assert failed.status_code == 500

    monkeypatch.setattr(app_module, "StreamingResponse", real_streaming_response)
    # Per-ticket and aggregate admission were both released exactly once:
    # the same ticket (and therefore the single capacity slot) can run again.
    retry = post_message(client, ticket_id, "Hello again")
    assert retry.status_code == 200
    assert "run_completed" in retry.text
