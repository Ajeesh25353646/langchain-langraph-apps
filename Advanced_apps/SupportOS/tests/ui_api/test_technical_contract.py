from langchain_core.messages import AIMessage

from support_api.technical_contract import (
    invoke_technical_agent,
    route_after_technical,
    transfer_reason_from_response,
)


def _tool_call_response(reason: str = "Needs account access") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "transfer_to_human",
                "args": {"reason": reason},
                "id": "call-1",
                "type": "tool_call",
            }
        ],
    )


def test_transfer_tool_call_requests_human_review() -> None:
    reason = transfer_reason_from_response(_tool_call_response())
    assert reason == "Needs account access"
    assert route_after_technical({"requires_human_approval": True}) == "escalation"


def test_plain_answer_does_not_transfer() -> None:
    response = AIMessage(content="No escalation is needed; restart the app.")
    assert transfer_reason_from_response(response) is None
    assert route_after_technical({"requires_human_approval": False}) == "respond"


def test_empty_transfer_reason_uses_default() -> None:
    reason = transfer_reason_from_response(_tool_call_response(reason="  "))
    assert reason == "Technical agent requested a human review."


def test_unrelated_tool_call_does_not_transfer() -> None:
    response = AIMessage(
        content="",
        tool_calls=[{"name": "other_tool", "args": {}, "id": "2", "type": "tool_call"}],
    )
    assert transfer_reason_from_response(response) is None


def test_invoke_falls_back_to_plain_call_when_tools_unsupported() -> None:
    calls: list[str] = []

    class FakeLlm:
        def bind_tools(self, _tools):
            raise RuntimeError("tools unsupported")

        def invoke(self, _messages):
            calls.append("plain")
            return AIMessage(content="Try restarting the app.")

    response = invoke_technical_agent(FakeLlm(), [])
    assert calls == ["plain"]
    assert transfer_reason_from_response(response) is None


def test_invoke_uses_tool_call_when_supported() -> None:
    expected = _tool_call_response()

    class FakeBound:
        def invoke(self, _messages):
            return expected

    class FakeLlm:
        def bind_tools(self, tools):
            assert tools[0]["function"]["name"] == "transfer_to_human"
            return FakeBound()

        def invoke(self, _messages):  # pragma: no cover - must not be called
            raise AssertionError("plain invoke should not be used")

    response = invoke_technical_agent(FakeLlm(), [])
    assert transfer_reason_from_response(response) == "Needs account access"
