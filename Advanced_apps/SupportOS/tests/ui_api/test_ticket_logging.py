"""Log-every-ticket, dedupe-upsert, retention, and transfer-tool fallback tests."""

import json
import sqlite3

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import logger as ticket_logger_module
from support_api.technical_contract import invoke_technical_agent
from tests.ui_api.test_api_workflows import create_ticket, make_workflow_client
from tests.ui_api.fakes import FakeGraph


@pytest.fixture()
def log_paths(tmp_path, monkeypatch):
    db = tmp_path / "support_logs.db"
    jsonl = tmp_path / "ticket_logs.jsonl"
    monkeypatch.setattr(ticket_logger_module, "LOGS_DB", str(db))
    monkeypatch.setattr(ticket_logger_module, "LOGS_JSONL", str(jsonl))
    monkeypatch.setenv("SUPPORT_LOG_RETENTION_DAYS", "90")
    return db, jsonl


def _state(resolution: str) -> dict:
    return {
        "messages": [HumanMessage(content="help"), AIMessage(content="hi")],
        "intent": "refund",
        "priority": "high",
        "sentiment": "frustrated",
        "refund_amount": 1250.0,
        "issue_description": "Refund has not arrived",
        "resolution": resolution,
        "summary": "",
    }


def test_save_ticket_log_upserts_once_per_ticket(log_paths) -> None:
    db, jsonl = log_paths
    ticket_logger_module.save_ticket_log(_state("first"), "ticket-1")
    ticket_logger_module.save_ticket_log(_state("second"), "ticket-1")

    conn = sqlite3.connect(str(db))
    rows = conn.execute(
        "SELECT resolution FROM ticket_logs WHERE ticket_id = 'ticket-1'"
    ).fetchall()
    conn.close()
    assert rows == [("second",)]  # one row, updated in place
    lines = jsonl.read_text().strip().splitlines()
    assert len(lines) == 1  # JSONL appended on first save only


def test_purge_old_logs_removes_only_expired_entries(log_paths) -> None:
    db, jsonl = log_paths
    ticket_logger_module.save_ticket_log(_state("old"), "ticket-old")
    ticket_logger_module.save_ticket_log(_state("new"), "ticket-new")
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE ticket_logs SET timestamp = '2000-01-01T00:00:00' WHERE ticket_id = 'ticket-old'"
    )
    conn.commit()
    conn.close()
    entries = [json.loads(x) for x in jsonl.read_text().strip().splitlines()]
    entries[0]["timestamp"] = "2000-01-01T00:00:00"
    jsonl.write_text("\n".join(json.dumps(e) for e in entries) + "\n")

    ticket_logger_module.purge_old_logs(retention_days=90)

    conn = sqlite3.connect(str(db))
    remaining = [r[0] for r in conn.execute("SELECT ticket_id FROM ticket_logs").fetchall()]
    conn.close()
    assert remaining == ["ticket-new"]
    remaining_jsonl = [json.loads(x)["ticket_id"] for x in jsonl.read_text().strip().splitlines()]
    assert remaining_jsonl == ["ticket-new"]


def test_resolve_logs_ticket_without_feedback() -> None:
    client, _, logger = make_workflow_client(FakeGraph())
    ticket_id = create_ticket(client)

    response = client.post(f"/api/tickets/{ticket_id}/resolve")

    assert response.status_code == 200
    assert [tid for _, tid in logger.calls] == [ticket_id]


class _BrokenBindLLM:
    """Mimics a provider whose bind_tools raises (transfer tool unavailable)."""

    def bind_tools(self, tools):  # noqa: ANN001 - fake signature
        raise RuntimeError("provider does not support tools")

    def invoke(self, messages):  # noqa: ANN001 - fake signature
        return "plain-answer"


def test_transfer_tool_fallback_warns_and_still_answers(capsys) -> None:
    result = invoke_technical_agent(_BrokenBindLLM(), [])
    out = capsys.readouterr().out
    assert result == "plain-answer"
    assert "transfer_to_human binding failed" in out
