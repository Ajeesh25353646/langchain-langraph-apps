"""Refund amount formatting and auto-approval result construction."""

from __future__ import annotations

from typing import Any


def format_inr(amount: float | int) -> str:
    return f"₹{amount:g}"


def auto_refund_result(refund_amount: float | int) -> dict[str, Any]:
    amount = format_inr(refund_amount)
    return {
        "requires_human_approval": False,
        "is_approved": True,
        "escalation_notes": f"Auto-processed (Amount: {amount}).",
        "resolution": (
            f"{amount} has been processed successfully. "
            "It should reflect in your account within 24-48 hours "
            "(2-4 business days). You will receive a confirmation email shortly."
        ),
    }
