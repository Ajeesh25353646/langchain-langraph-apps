import sqlite3
import json
import os
from datetime import datetime
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

LOGS_DB = "support_logs.db"
LOGS_JSONL = "ticket_logs.jsonl"

def init_db():
    """Initialize the SQLite database for AI logs."""
    conn = sqlite3.connect(LOGS_DB)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS ticket_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT,
            timestamp DATETIME,
            intent TEXT,
            priority TEXT,
            sentiment TEXT,
            refund_amount REAL,
            issue_description TEXT,
            resolution TEXT,
            summary TEXT,
            chat_history TEXT,
            full_state_json TEXT
        )
    """)
    conn.commit()
    conn.close()

def purge_old_logs(retention_days: int = 90) -> None:
    """Delete ticket logs older than retention_days from both stores.

    Local files only: on Cloud Run the filesystem is ephemeral (scale-to-zero
    recycles instances), so durable logging belongs to object storage /
    Cloud Logging in the upgrade - this purge bounds local demo growth.
    """
    if retention_days <= 0:
        return
    cutoff = (datetime.now().timestamp() - retention_days * 86400)
    cutoff_iso = datetime.fromtimestamp(cutoff).isoformat()
    try:
        conn = sqlite3.connect(LOGS_DB)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM ticket_logs WHERE timestamp < ?", (cutoff_iso,))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error purging SQLite logs: {e}")
    try:
        if os.path.exists(LOGS_JSONL):
            kept = []
            with open(LOGS_JSONL) as f:
                for line in f:
                    try:
                        ts = json.loads(line).get("timestamp", "")
                        if ts >= cutoff_iso:
                            kept.append(line)
                    except Exception:
                        kept.append(line)
            with open(LOGS_JSONL, "w") as f:
                f.writelines(kept)
    except Exception as e:
        print(f"Error purging JSONL logs: {e}")


def save_ticket_log(state_values: dict, ticket_id: str):
    """Save the ticket data to both SQLite and JSONL (once per ticket).

    Re-logging the same ticket (resolve, then feedback) updates the SQLite
    row instead of inserting a duplicate; JSONL is appended only on first save.
    """
    init_db()
    
    timestamp = datetime.now().isoformat()
    
    # 1. Prepare human-readable history
    formatted_history = []
    for msg in state_values.get("messages", []):
        if isinstance(msg, HumanMessage):
            role = "Customer"
        elif isinstance(msg, AIMessage):
            role = "AI"
        elif isinstance(msg, SystemMessage):
            role = "System"
        else:
            role = "Other"
        formatted_history.append(f"{role}: {msg.content}")
    
    history_str = "\n".join(formatted_history)
    
    # 2. Prepare serializable state for JSON
    # We strip the complex message objects and replace them with simple strings
    serializable_state = state_values.copy()
    serializable_state["messages"] = formatted_history
    state_json = json.dumps(serializable_state)
    
    # --- Save to SQLite (upsert by ticket_id: one row per ticket) ---
    first_save = True
    values = (
        ticket_id,
        timestamp,
        state_values.get("intent"),
        state_values.get("priority"),
        state_values.get("sentiment"),
        state_values.get("refund_amount"),
        state_values.get("issue_description"),
        state_values.get("resolution"),
        state_values.get("summary"),
        history_str,
        state_json
    )
    try:
        conn = sqlite3.connect(LOGS_DB)
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM ticket_logs WHERE ticket_id = ? LIMIT 1", (ticket_id,))
        existing = cursor.fetchone()
        if existing:
            first_save = False
            cursor.execute("""
                UPDATE ticket_logs SET timestamp = ?, intent = ?, priority = ?,
                sentiment = ?, refund_amount = ?, issue_description = ?,
                resolution = ?, summary = ?, chat_history = ?, full_state_json = ?
                WHERE ticket_id = ?
            """, values[1:] + (ticket_id,))
        else:
            cursor.execute("""
                INSERT INTO ticket_logs (
                    ticket_id, timestamp, intent, priority, sentiment,
                    refund_amount, issue_description, resolution,
                    summary, chat_history, full_state_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, values)
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error saving to SQLite: {e}")

    # --- Save to JSONL (first save of this ticket only) ---
    if first_save:
        try:
            log_entry = {
                "ticket_id": ticket_id,
                "timestamp": timestamp,
                "data": serializable_state
            }
            with open(LOGS_JSONL, "a") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception as e:
            print(f"Error saving to JSONL: {e}")

    # Bound local log growth (no-op when SUPPORT_LOG_RETENTION_DAYS<=0).
    try:
        purge_old_logs(int(os.environ.get("SUPPORT_LOG_RETENTION_DAYS", "90")))
    except Exception:
        pass
