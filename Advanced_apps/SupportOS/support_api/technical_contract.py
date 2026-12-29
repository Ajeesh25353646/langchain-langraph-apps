"""Agent-controlled human-transfer signal for the technical agent."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

TRANSFER_TOOL_NAME = "transfer_to_human"
DEFAULT_TRANSFER_REASON = "Technical agent requested a human review."

TRANSFER_TO_HUMAN_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TRANSFER_TOOL_NAME,
        "description": (
            "Transfer this ticket to a human supervisor when you cannot safely "
            "resolve the issue yourself, for example because it requires account "
            "access or manual intervention, previous solutions failed, or you "
            "do not know the answer. Do not call this when you can answer from "
            "the provided context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Short reason a human should take over this ticket.",
                }
            },
            "required": ["reason"],
        },
    },
}


class TransferToHumanArgs(BaseModel):
    reason: str = Field(default="", description="Short reason a human should take over this ticket.")


def _tool_call_name_and_args(call: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(call, Mapping):
        args = call.get("args") or call.get("input") or {}
        return str(call.get("name") or ""), args if isinstance(args, Mapping) else {}
    return "", {}


def transfer_reason_from_response(response: Any) -> str | None:
    """Return the transfer reason when the agent called the transfer tool."""
    candidates: list[Any] = []
    candidates.extend(getattr(response, "tool_calls", None) or [])
    content = getattr(response, "content", None)
    if isinstance(content, list):
        candidates.extend(
            block
            for block in content
            if isinstance(block, Mapping) and block.get("type") in {"tool_use", "tool_call"}
        )
    for call in candidates:
        name, args = _tool_call_name_and_args(call)
        if name != TRANSFER_TOOL_NAME:
            continue
        reason = str(args.get("reason") or "").strip()
        return reason or DEFAULT_TRANSFER_REASON
    return None


def invoke_technical_agent(llm: Any, messages: list[Any]) -> Any:
    """Invoke the technical agent with the transfer tool when supported."""
    try:
        return llm.bind_tools([TRANSFER_TO_HUMAN_TOOL]).invoke(messages)
    except Exception as exc:
        # Without the tool bound the agent can never request a human transfer
        # this turn; make that degradation visible instead of silent.
        print(
            "[TECHNICAL] transfer_to_human binding failed "
            f"({type(exc).__name__}), falling back to plain invoke - "
            "agent cannot escalate via tool this turn",
            flush=True,
        )
        return llm.invoke(messages)


def route_after_technical(state: Mapping[str, Any]) -> Literal["respond", "escalation"]:
    return "escalation" if state.get("requires_human_approval") is True else "respond"
