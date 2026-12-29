from support_api.money import auto_refund_result, format_inr


def test_format_inr_drops_trailing_decimal() -> None:
    assert format_inr(500.0) == "₹500"
    assert format_inr(1000) == "₹1000"
    assert format_inr(999.5) == "₹999.5"


def test_auto_refund_result_is_single_message_without_messages_key() -> None:
    result = auto_refund_result(500.0)
    assert result["requires_human_approval"] is False
    assert result["is_approved"] is True
    assert "messages" not in result
    assert result["resolution"].startswith("₹500 has been processed successfully.")
    assert "₹500.0" not in result["resolution"]
    assert "₹500" in result["escalation_notes"]
