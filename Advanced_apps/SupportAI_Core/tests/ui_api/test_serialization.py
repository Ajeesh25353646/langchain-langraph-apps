import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from support_api.registry import TicketRegistry
from support_api.serialization import build_raw_state, build_snapshot
from tests.ui_api.fakes import make_state


def test_review_snapshot_is_display_safe_and_does_not_mutate_state() -> None:
    registry = TicketRegistry()
    ticket = registry.create()
    source = make_state(
        next_nodes=("human_review",),
        escalation_notes="Refund exceeds the autonomous limit.",
    )

    snapshot = build_snapshot(ticket, source)

    assert snapshot["ticket"] == {
        "id": ticket.id,
        "shortId": ticket.id[:8].upper(),
        "status": "review",
        "isResolved": False,
        "feedbackSubmitted": False,
        "createdAt": ticket.created_at,
    }
    assert snapshot["messages"] == [
        {"id": "human-1", "role": "user", "content": "[NAME] needs help"}
    ]
    assert snapshot["intelligence"] == {
        "intent": "refund",
        "priority": "high",
        "sentiment": "frustrated",
        "refundAmount": 1250.0,
        "issueDescription": "Refund has not arrived",
    }
    assert snapshot["orchestration"] == {
        "next": ["human_review"],
        "awaitingReview": True,
        "escalationNotes": "Refund exceeds the autonomous limit.",
        "supervisorNotes": None,
    }
    assert source.values["messages"][0].content == (
        "<USER_INPUT>\n[NAME] needs help\n</USER_INPUT>"
    )
    raw = build_raw_state(source)
    assert "api_key" not in raw
    assert raw["messages"] == snapshot["messages"]
    json.dumps(raw)


def test_resolved_status_takes_precedence_over_pending_review() -> None:
    registry = TicketRegistry()
    ticket = registry.create()
    ticket = registry.resolve(ticket.id)

    snapshot = build_snapshot(ticket, make_state(next_nodes=("human_review",)))

    assert snapshot["ticket"]["status"] == "resolved"
    assert snapshot["ticket"]["isResolved"] is True
    assert snapshot["orchestration"]["awaitingReview"] is True


def test_empty_graph_state_produces_an_honest_empty_ticket() -> None:
    ticket = TicketRegistry().create()

    snapshot = build_snapshot(ticket, None)

    assert snapshot["ticket"]["status"] == "active"
    assert snapshot["messages"] == []
    assert snapshot["intelligence"] == {
        "intent": None,
        "priority": None,
        "sentiment": None,
        "refundAmount": None,
        "issueDescription": None,
    }
    assert snapshot["orchestration"] == {
        "next": [],
        "awaitingReview": False,
        "escalationNotes": None,
        "supervisorNotes": None,
    }
    assert build_raw_state(None) == {}


def test_message_content_blocks_and_roles_are_normalized() -> None:
    ticket = TicketRegistry().create()
    source = make_state(
        {
            "messages": [
                HumanMessage(
                    content=[
                        {"type": "text", "text": "first"},
                        {"type": "image_url", "image_url": {"url": "secret"}},
                        {"type": "text", "text": "second"},
                    ]
                ),
                AIMessage(content=""),
                SystemMessage(content="Policy", id="system-1"),
            ]
        }
    )

    assert build_snapshot(ticket, source)["messages"] == [
        {"id": "message-0", "role": "user", "content": "first\nsecond"},
        {"id": "message-1", "role": "assistant", "content": ""},
        {"id": "system-1", "role": "system", "content": "Policy"},
    ]


def test_only_the_outer_user_input_wrapper_is_removed() -> None:
    ticket = TicketRegistry().create()
    source = make_state(
        {
            "messages": [
                HumanMessage(
                    content="<USER_INPUT>\nkeep </USER_INPUT> inside\n</USER_INPUT>",
                    id="human-1",
                )
            ]
        }
    )

    content = build_snapshot(ticket, source)["messages"][0]["content"]

    assert content == "keep </USER_INPUT> inside"
