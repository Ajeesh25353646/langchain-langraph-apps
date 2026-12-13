"""Allowlisted, display-safe serialization of LangGraph snapshots."""

from __future__ import annotations

from typing import Any, Literal, Protocol, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .registry import TicketRecord

TicketStatus = Literal["active", "review", "resolved"]


class TicketInfo(TypedDict):
    id: str
    shortId: str
    status: TicketStatus
    isResolved: bool
    feedbackSubmitted: bool
    createdAt: str


class ChatMessage(TypedDict):
    id: str
    role: Literal["user", "assistant", "system"]
    content: str


class TicketSnapshot(TypedDict):
    ticket: TicketInfo
    messages: list[ChatMessage]
    intelligence: dict[str, Any]
    orchestration: dict[str, Any]


class StateSnapshotLike(Protocol):
    values: dict[str, Any]
    next: tuple[str, ...]
    tasks: list[Any]


RAW_STATE_FIELDS = (
    "ticket_id",
    "customer_id",
    "intent",
    "priority",
    "sentiment",
    "refund_amount",
    "issue_description",
    "resolution",
    "requires_human_approval",
    "is_approved",
    "is_resolved",
    "is_blocked",
    "escalation_notes",
    "summary",
    "user_rating",
    "user_feedback",
    "supervisor_notes",
)


def _display_text(content: Any) -> str:
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                text_parts.append(block["text"])
        text = "\n".join(text_parts)
    elif isinstance(content, str):
        text = content
    else:
        return ""

    stripped = text.strip()
    if stripped.startswith("<USER_INPUT>") and stripped.endswith("</USER_INPUT>"):
        opening = "<USER_INPUT>"
        closing = "</USER_INPUT>"
        return stripped[len(opening) : -len(closing)].strip()
    return text


def _messages(values: dict[str, Any]) -> list[ChatMessage]:
    serialized: list[ChatMessage] = []
    for index, message in enumerate(values.get("messages", [])):
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        elif isinstance(message, SystemMessage):
            role = "system"
        else:
            continue
        serialized.append(
            {
                "id": message.id or f"message-{index}",
                "role": role,
                "content": _display_text(message.content),
            }
        )
    return serialized


def _review_details(state: StateSnapshotLike | None) -> tuple[bool, str | None]:
    if state is None:
        return False, None
    awaiting_review = "human_review" in (state.next or ())
    reason = state.values.get("escalation_notes")
    for task in state.tasks or []:
        for interruption in getattr(task, "interrupts", []) or []:
            value = getattr(interruption, "value", {})
            if isinstance(value, dict) and value.get("escalation_notes"):
                reason = value["escalation_notes"]
                break
    return awaiting_review, reason


def build_snapshot(
    ticket: TicketRecord,
    state: StateSnapshotLike | None,
    include_supervisor_notes: bool = False,
) -> TicketSnapshot:
    values = state.values if state is not None else {}
    awaiting_review, reason = _review_details(state)
    if ticket.resolved:
        status: TicketStatus = "resolved"
    elif awaiting_review:
        status = "review"
    else:
        status = "active"

    return {
        "ticket": {
            "id": ticket.id,
            "shortId": ticket.id[:8].upper(),
            "status": status,
            "isResolved": ticket.resolved,
            "feedbackSubmitted": ticket.rating is not None,
            "createdAt": ticket.created_at,
        },
        "messages": _messages(values),
        "intelligence": {
            "intent": values.get("intent"),
            "priority": values.get("priority"),
            "sentiment": values.get("sentiment"),
            "refundAmount": values.get("refund_amount") or None,
            "issueDescription": values.get("issue_description"),
        },
        "orchestration": {
            "next": list(state.next or ()) if state is not None else [],
            "awaitingReview": awaiting_review,
            "escalationNotes": reason,
            "supervisorNotes": (
                ticket.supervisor_notes
                if ticket.supervisor_notes is not None
                else values.get("supervisor_notes")
            )
            if include_supervisor_notes
            else None,
        },
    }


def build_raw_state(
    state: StateSnapshotLike | None,
    supervisor_notes: str | None = None,
) -> dict[str, Any]:
    if state is None:
        return {}
    raw = {
        field: state.values[field]
        for field in RAW_STATE_FIELDS
        if field in state.values
        and isinstance(state.values[field], (str, int, float, bool, list, dict, type(None)))
    }
    if supervisor_notes is not None:
        raw["supervisor_notes"] = supervisor_notes
    raw["messages"] = _messages(state.values)
    return raw
