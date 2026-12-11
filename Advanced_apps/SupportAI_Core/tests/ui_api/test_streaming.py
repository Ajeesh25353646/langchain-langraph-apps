import asyncio
import json
import threading

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage

from support_api.registry import TicketRegistry
from support_api.serialization import build_snapshot
from support_api.streaming import (
    StreamEvent,
    async_sse_bytes,
    encode_sse,
    iter_message_events,
)
from tests.ui_api.fakes import FakeGraph, make_ai_message, make_state


def test_technical_run_preserves_node_and_token_order() -> None:
    graph = FakeGraph(
        chunks=[
            {"type": "updates", "data": {"guardrail": {"is_blocked": False}}},
            {"type": "updates", "data": {"triage": {"intent": "technical_issue"}}},
            {
                "type": "messages",
                "data": (AIMessageChunk(content="Hello"), {"langgraph_node": "technical"}),
            },
            {
                "type": "messages",
                "data": (AIMessageChunk(content=" there"), {"langgraph_node": "technical"}),
            },
            {"type": "updates", "data": {"technical": {"resolution": "Hello there"}}},
            {"type": "updates", "data": {"respond": {}}},
        ]
    )
    ticket = TicketRegistry().create()

    events = list(
        iter_message_events(
            graph,
            ticket,
            "Checkout fails",
            lambda state: build_snapshot(ticket, state),
        )
    )

    assert [event.name for event in events] == [
        "run_started",
        "node",
        "node",
        "node",
        "token",
        "token",
        "node",
        "node",
        "snapshot",
        "run_completed",
    ]
    assert events[1].data["node"] == "guardrail"
    assert events[1].data["status"] == "complete"
    assert events[2].data["node"] == "triage"
    assert events[2].data["nextNode"] == "technical"
    assert events[3].data == {
        "node": "technical",
        "status": "active",
        "label": "Technical specialist",
        "nextNode": None,
    }
    assert [event.data["delta"] for event in events[4:6]] == ["Hello", " there"]
    assert events[-2].data["snapshot"] == build_snapshot(ticket, graph.state)
    assert events[-1].data["answer"] == "Hello there"
    assert events[-1].data["status"] == "complete"
    args, kwargs = graph.stream_calls[0]
    assert args[0]["messages"][0].content == "Checkout fails"
    assert isinstance(args[0]["messages"][0], HumanMessage)
    assert args[1] == {"configurable": {"thread_id": ticket.id}}
    assert kwargs == {"stream_mode": ["updates", "messages"], "version": "v2"}


def test_interrupt_chunk_is_not_emitted_as_node_event() -> None:
    graph = FakeGraph(
        chunks=[
            {"type": "updates", "data": {"guardrail": {"is_blocked": False}}},
            {"type": "updates", "data": {"triage": {"intent": "refund"}}},
            {
                "type": "updates",
                "data": {"escalation": {"requires_human_approval": True}},
            },
            {"type": "updates", "data": {"__interrupt__": [{"value": {"type": "human_approval"}}]}},
        ],
        state=make_state(next_nodes=("human_review",)),
    )
    ticket = TicketRegistry().create()

    events = list(
        iter_message_events(
            graph,
            ticket,
            "I want a refund of ₹5,000",
            lambda state: build_snapshot(ticket, state),
        )
    )

    node_names = [
        event.data["node"] for event in events if event.name == "node"
    ]
    assert "__interrupt__" not in node_names
    assert events[-1].name == "run_completed"
    assert events[-1].data["status"] == "review"


def test_off_topic_run_emits_one_complete_fallback_message() -> None:
    state = make_state(
        {
            "messages": [
                *make_state().values["messages"],
                make_ai_message("Kindly ask a relevant query regarding our services."),
            ]
        }
    )
    graph = FakeGraph(
        chunks=[
            {"type": "updates", "data": {"off_topic": {}}},
            {"type": "updates", "data": {"respond": {}}},
        ],
        state=state,
    )
    ticket = TicketRegistry().create()

    events = list(
        iter_message_events(
            graph,
            ticket,
            "Tell me a joke",
            lambda current: build_snapshot(ticket, current),
        )
    )

    fallback = [event for event in events if event.name == "message"]
    assert len(fallback) == 1
    assert fallback[0].data == {
        "message": {
            "id": "ai-1",
            "role": "assistant",
            "content": "Kindly ask a relevant query regarding our services.",
        }
    }
    assert events[-1].data["answer"] == (
        "Kindly ask a relevant query regarding our services."
    )


def test_inquiry_tokens_stream_and_guardrail_blocks_are_safe() -> None:
    ticket = TicketRegistry().create()
    inquiry_graph = FakeGraph(
        chunks=[
            {
                "type": "messages",
                "data": (AIMessageChunk(content="Answer"), {"langgraph_node": "inquiry"}),
            }
        ]
    )
    inquiry_events = list(
        iter_message_events(
            inquiry_graph,
            ticket,
            "Question",
            lambda current: build_snapshot(ticket, current),
        )
    )
    assert inquiry_events[1].data["node"] == "inquiry"
    assert inquiry_events[1].data["status"] == "active"
    assert inquiry_events[2].data == {"delta": "Answer"}

    blocked_graph = FakeGraph(
        chunks=[
            {
                "type": "updates",
                "data": {"guardrail": {"is_blocked": True, "secret": "hidden"}},
            }
        ]
    )
    blocked_events = list(
        iter_message_events(
            blocked_graph,
            ticket,
            "Unsafe",
            lambda current: build_snapshot(ticket, current),
        )
    )
    assert blocked_events[1].data["status"] == "blocked"
    assert blocked_events[1].data["nextNode"] == "respond"
    assert "secret" not in json.dumps(blocked_events[1].data)


def test_interrupted_run_pauses_at_review_without_completing_response() -> None:
    graph = FakeGraph(
        chunks=[{"type": "updates", "data": {"escalation": {"refund_amount": 1250}}}],
        state=make_state(next_nodes=("human_review",)),
    )
    ticket = TicketRegistry().create()

    events = list(
        iter_message_events(
            graph,
            ticket,
            "Refund this order",
            lambda current: build_snapshot(ticket, current),
        )
    )

    assert events[-3].name == "node"
    assert events[-3].data == {
        "node": "human_review",
        "status": "review",
        "label": "Human decision required",
        "nextNode": None,
    }
    assert events[-2].name == "snapshot"
    assert events[-1].data["status"] == "review"
    assert not any(
        event.name == "node"
        and event.data["node"] == "respond"
        and event.data["status"] == "complete"
        for event in events
    )


def test_graph_exception_becomes_a_safe_run_failed_event() -> None:
    graph = FakeGraph(stream_error=RuntimeError("api_key=must-not-leak"))
    ticket = TicketRegistry().create()

    events = list(
        iter_message_events(
            graph,
            ticket,
            "Question",
            lambda current: build_snapshot(ticket, current),
        )
    )

    assert events[-1].name == "run_failed"
    assert events[-1].data["code"] == "graph_run_failed"
    assert events[-1].data["message"] == (
        "The support agent could not complete this run."
    )
    assert "must-not-leak" not in json.dumps(events[-1].data)


def test_sse_encoding_is_compact_utf8() -> None:
    encoded = encode_sse(StreamEvent("token", {"delta": "₹"}))

    assert encoded.decode("utf-8") == 'event: token\ndata: {"delta":"₹"}\n\n'


def test_technical_flag_true_routes_to_escalation() -> None:
    graph = FakeGraph(
        chunks=[
            {"type": "updates", "data": {"guardrail": {"is_blocked": False}}},
            {"type": "updates", "data": {"triage": {"intent": "technical_issue"}}},
            {
                "type": "updates",
                "data": {"technical": {"resolution": "Needs account access", "requires_human_approval": True}},
            },
            {"type": "updates", "data": {"escalation": {"requires_human_approval": True}}},
        ]
    )
    ticket = TicketRegistry().create()

    events = list(
        iter_message_events(
            graph,
            ticket,
            "Checkout fails",
            lambda state: build_snapshot(ticket, state),
        )
    )

    technical = [
        event for event in events
        if event.name == "node" and event.data["node"] == "technical" and event.data["status"] == "complete"
    ]
    assert technical and technical[0].data["nextNode"] == "escalation"


@pytest.mark.asyncio
async def test_async_bridge_yields_every_produced_chunk() -> None:
    def producer(stop_event: threading.Event):
        assert not stop_event.is_set()
        yield b"first"
        yield b"second"

    chunks = [chunk async for chunk in async_sse_bytes(producer)]

    assert chunks == [b"first", b"second"]


@pytest.mark.asyncio
async def test_closing_the_bridge_signals_producer_and_stops_consumption() -> None:
    producer_started = threading.Event()
    producer_stopped = threading.Event()

    def producer(stop_event: threading.Event):
        yield b"first"
        producer_started.set()
        if stop_event.wait(2):
            producer_stopped.set()
            return
        yield b"must-not-be-consumed"

    stream = async_sse_bytes(producer)
    assert await asyncio.wait_for(anext(stream), timeout=1) == b"first"
    await asyncio.to_thread(producer_started.wait, 1)

    await asyncio.wait_for(stream.aclose(), timeout=1)

    assert await asyncio.to_thread(producer_stopped.wait, 1)
    assert producer_stopped.is_set()


@pytest.mark.asyncio
async def test_async_bridge_on_done_waits_for_blocked_producer() -> None:
    producer_started = threading.Event()
    release_producer = threading.Event()
    done_calls: list[bool] = []

    def producer(stop_event: threading.Event):
        yield b"first"
        producer_started.set()
        release_producer.wait(5)
        yield b"second"

    stream = async_sse_bytes(producer, on_done=lambda: done_calls.append(True))
    assert await asyncio.wait_for(anext(stream), timeout=1) == b"first"
    assert await asyncio.to_thread(producer_started.wait, 1)

    await asyncio.wait_for(stream.aclose(), timeout=1)
    assert done_calls == []

    release_producer.set()
    for _ in range(100):
        if done_calls:
            break
        await asyncio.sleep(0.01)
    assert done_calls == [True]
