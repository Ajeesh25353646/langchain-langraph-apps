"""Translate LangGraph chunks into safe SSE events without blocking FastAPI."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from .registry import TicketRecord
from .serialization import StateSnapshotLike, TicketSnapshot
from .technical_contract import route_after_technical

logger = logging.getLogger(__name__)

SnapshotProvider = Callable[[StateSnapshotLike | None], TicketSnapshot]
ByteProducer = Callable[[threading.Event], Iterator[bytes]]

NODE_LABELS = {
    "guardrail": "Safety check",
    "pii_detection": "Personal-data protection",
    "summarize": "Conversation summary",
    "triage": "Understand request",
    "technical": "Technical specialist",
    "inquiry": "Inquiry specialist",
    "escalation": "Refund specialist",
    "off_topic": "Domain check",
    "human_review": "Human review",
    "respond": "Response ready",
}
SPECIALIST_NODES = {"technical", "inquiry", "escalation", "off_topic"}


@dataclass(frozen=True)
class StreamEvent:
    name: str
    data: dict[str, Any]


def encode_sse(event: StreamEvent) -> bytes:
    payload = json.dumps(event.data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event.name}\ndata: {payload}\n\n".encode("utf-8")


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    return ""


def _next_node(node_name: str, node_state: dict[str, Any]) -> str | None:
    if node_name == "guardrail":
        return "respond" if node_state.get("is_blocked") else "pii_detection"
    if node_name == "pii_detection":
        return "summarize"
    if node_name == "summarize":
        return "triage"
    if node_name == "triage":
        intent = node_state.get("intent")
        if intent == "refund":
            return "escalation"
        if intent == "technical_issue":
            return "technical"
        if intent == "off_topic":
            return "off_topic"
        return "inquiry"
    if node_name == "technical":
        return route_after_technical(node_state)
    if node_name in {"inquiry", "off_topic", "human_review"}:
        return "respond"
    if node_name == "escalation":
        return "human_review"
    return None


def _node_event(
    node_name: str,
    status: str,
    *,
    next_node: str | None = None,
    label: str | None = None,
) -> StreamEvent:
    return StreamEvent(
        "node",
        {
            "node": node_name,
            "status": status,
            "label": label or NODE_LABELS.get(node_name, node_name),
            "nextNode": next_node,
        },
    )


def iter_message_events(
    graph: Any,
    ticket: TicketRecord,
    prompt: str,
    snapshot_provider: SnapshotProvider,
    channel: str = "text",
) -> Iterator[StreamEvent]:
    """Run one graph turn and yield only allowlisted transport events."""

    run_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": ticket.id}}
    response_parts: list[str] = []
    active_specialist: str | None = None
    yield StreamEvent("run_started", {"ticketId": ticket.id, "runId": run_id})

    try:
        for chunk in graph.stream(
            {"messages": [HumanMessage(content=prompt)], "channel": channel},
            config,
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            chunk_type = chunk.get("type")
            if chunk_type == "updates":
                for node_name, raw_state in chunk.get("data", {}).items():
                    if node_name not in NODE_LABELS:
                        continue
                    node_state = raw_state if isinstance(raw_state, dict) else {}
                    next_node = _next_node(node_name, node_state)
                    if node_name == "guardrail" and node_state.get("is_blocked"):
                        status = "blocked"
                        label = "Blocked by safety system"
                    else:
                        status = "complete"
                        if node_name == "triage":
                            label = f"Intent: {node_state.get('intent', 'unknown')}"
                        else:
                            label = NODE_LABELS.get(node_name, node_name)
                    yield _node_event(
                        node_name,
                        status,
                        next_node=next_node,
                        label=label,
                    )
                    active_specialist = None
                    if next_node in SPECIALIST_NODES:
                        active_specialist = next_node
                        yield _node_event(next_node, "active")

            elif chunk_type == "messages":
                message, metadata = chunk.get("data", (None, {}))
                node_name = metadata.get("langgraph_node")
                if node_name not in {"technical", "inquiry"}:
                    continue
                if active_specialist != node_name:
                    active_specialist = node_name
                    yield _node_event(node_name, "active")
                delta = _content_text(getattr(message, "content", ""))
                if delta:
                    response_parts.append(delta)
                    yield StreamEvent("token", {"delta": delta})

        final_state = graph.get_state(config)
        awaiting_review = final_state is not None and "human_review" in (
            final_state.next or ()
        )
        if not response_parts and final_state is not None and not awaiting_review:
            for message in reversed(final_state.values.get("messages", [])):
                if isinstance(message, AIMessage):
                    content = _content_text(message.content)
                    if content:
                        response_parts.append(content)
                        yield StreamEvent(
                            "message",
                            {
                                "message": {
                                    "id": message.id or "assistant-fallback",
                                    "role": "assistant",
                                    "content": content,
                                }
                            },
                        )
                    break

        if awaiting_review:
            yield _node_event(
                "human_review",
                "review",
                label="Human decision required",
            )
        yield StreamEvent("snapshot", {"snapshot": snapshot_provider(final_state)})
        yield StreamEvent(
            "run_completed",
            {
                "ticketId": ticket.id,
                "runId": run_id,
                "status": "review" if awaiting_review else "complete",
                "answer": "".join(response_parts),
            },
        )
    except Exception:
        logger.exception("Support graph run failed for ticket %s", ticket.id)
        yield StreamEvent(
            "run_failed",
            {
                "ticketId": ticket.id,
                "runId": run_id,
                "code": "graph_run_failed",
                "message": "The support agent could not complete this run.",
                "stage": active_specialist,
            },
        )


async def async_sse_bytes(
    producer: ByteProducer,
    on_done: Callable[[], None] | None = None,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> AsyncIterator[bytes]:
    """Bridge one blocking producer through a bounded queue and async iterator."""

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=64)
    stop_event = threading.Event()
    done = object()
    pending: list[concurrent.futures.Future[Any] | None] = [None]

    def put(item: Any) -> bool:
        future = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
        pending[0] = future
        try:
            while not stop_event.is_set():
                try:
                    future.result(timeout=0.1)
                    return True
                except concurrent.futures.TimeoutError:
                    continue
                except (concurrent.futures.CancelledError, RuntimeError):
                    return False
        finally:
            pending[0] = None
        future.cancel()
        return False

    def work() -> None:
        try:
            for chunk in producer(stop_event):
                if stop_event.is_set() or not put(chunk):
                    return
            if not stop_event.is_set():
                put(done)
        except Exception:
            logger.exception("SSE producer failed")
            if not stop_event.is_set():
                put(done)

    owns_executor = executor is None
    if owns_executor:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    worker = executor.submit(work)
    notified = False
    notify_lock = threading.Lock()

    def notify_done(_future: concurrent.futures.Future) -> None:
        nonlocal notified
        with notify_lock:
            if notified:
                return
            notified = True
        try:
            if on_done is not None:
                on_done()
        finally:
            if owns_executor:
                executor.shutdown(wait=False)

    worker.add_done_callback(notify_done)
    try:
        while True:
            item = await queue.get()
            if item is done:
                break
            yield item
    finally:
        stop_event.set()
        future = pending[0]
        if future is not None:
            future.cancel()
        if worker.done():
            try:
                worker.result()
            except Exception:
                pass
            notify_done(worker)
        else:
            worker.cancel()
