"""Small graph-state fakes shared by the transport tests."""

import threading
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage


def make_state(
    values: dict[str, Any] | None = None,
    *,
    next_nodes: tuple[str, ...] = (),
    escalation_notes: str | None = None,
) -> SimpleNamespace:
    if values is None:
        values = {
            "messages": [
                HumanMessage(
                    content="<USER_INPUT>\n[NAME] needs help\n</USER_INPUT>",
                    id="human-1",
                )
            ],
            "intent": "refund",
            "priority": "high",
            "sentiment": "frustrated",
            "refund_amount": 1250.0,
            "issue_description": "Refund has not arrived",
            "resolution": "A human will review this refund.",
            "api_key": "must-never-leave-the-server",
        }
    interrupts = []
    if escalation_notes is not None:
        interrupts = [SimpleNamespace(value={"escalation_notes": escalation_notes})]
    tasks = [SimpleNamespace(interrupts=interrupts)] if next_nodes else []
    return SimpleNamespace(values=values, next=next_nodes, tasks=tasks)


def make_stream_chunk(kind: str, data: Any) -> dict[str, Any]:
    return {"type": kind, "data": data}


def make_ai_message(content: str, *, message_id: str = "ai-1") -> AIMessage:
    return AIMessage(content=content, id=message_id)


class FakeGraph:
    """A synchronous graph double; no model or external service is touched."""

    def __init__(
        self,
        chunks: list[dict[str, Any]] | None = None,
        state: SimpleNamespace | None = None,
        stream_error: Exception | None = None,
    ) -> None:
        self.chunks = chunks or []
        self.state = state or make_state()
        self.stream_error = stream_error
        self.stream_calls: list[tuple[tuple, dict[str, Any]]] = []
        self.update_calls: list[tuple[dict[str, Any], dict[str, Any], str | None]] = []
        self.invoke_calls: list[tuple[Any, dict[str, Any]]] = []

    def stream(self, *args: Any, **kwargs: Any):
        self.stream_calls.append((args, kwargs))
        if self.stream_error is not None:
            raise self.stream_error
        yield from self.chunks

    def get_state(self, config: dict[str, Any]) -> SimpleNamespace:
        return self.state

    def update_state(
        self,
        config: dict[str, Any],
        values: dict[str, Any],
        as_node: str | None = None,
    ) -> SimpleNamespace:
        self.update_calls.append((config, values, as_node))
        updates = dict(values)
        if "messages" in updates:
            updates["messages"] = [*self.state.values.get("messages", []), *updates["messages"]]
        self.state.values.update(updates)
        if as_node == "escalation" and values.get("requires_human_approval"):
            self.state.next = ("human_review",)
        return self.state

    def invoke(self, command: Any, config: dict[str, Any]) -> dict[str, Any]:
        self.invoke_calls.append((command, config))
        if command is None:
            self.state.next = ("human_review",)
            return self.state.values
        self.state.values["is_approved"] = command.resume["approved"]
        self.state.values["supervisor_notes"] = command.resume["comment"]
        self.state.next = ()
        return self.state.values


class BlockingFakeGraph(FakeGraph):
    """Fake graph whose stream blocks until the test releases it."""

    def __init__(self, chunks: list[dict[str, Any]] | None = None) -> None:
        super().__init__(chunks=chunks)
        self.entered = threading.Event()
        self.release = threading.Event()

    def stream(self, *args: Any, **kwargs: Any):
        self.stream_calls.append((args, kwargs))
        if self.stream_error is not None:
            raise self.stream_error
        self.entered.set()
        self.release.wait(10)
        yield from self.chunks
