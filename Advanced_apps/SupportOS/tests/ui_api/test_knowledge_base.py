import json
from pathlib import Path

KB_PATH = Path(__file__).resolve().parents[2] / "kb.json"


def test_knowledge_base_contains_no_template_placeholders() -> None:
    docs = json.loads(KB_PATH.read_text())
    offenders = [
        doc.get("question", "<no question>")
        for doc in docs
        if "{{" in (doc.get("question") or "") or "{{" in (doc.get("answer") or "")
    ]
    assert offenders == []
