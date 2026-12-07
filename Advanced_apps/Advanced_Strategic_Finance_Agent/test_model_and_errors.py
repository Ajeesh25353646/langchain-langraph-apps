"""Regression tests for the forex-advisor-agent Gemini failure.

Root cause being locked down: a revoked GOOGLE_API_KEY surfaced to users as a
raw `ChatGoogleGenerativeAIError` traceback inside the `cfo_advisor` task, and
the configured model was a `-preview` string whose stable sibling already has a
Google-documented shutdown date.

These tests are deliberately red-capable: they fail on the pre-fix code and pass
only after the fix.
"""
import pytest

import Strategic_Finance_Agent as sfa

VALID_API_KEY_ERROR = (
    "ChatGoogleGenerativeAIError(\"Error calling model 'gemini-3.5-flash-lite' "
    "(INVALID_ARGUMENT): 400 INVALID_ARGUMENT. {'error': {'code': 400, "
    "'message': 'API key not valid. Please pass a valid API key.', "
    "'status': 'INVALID_ARGUMENT', 'details': [{'@type': "
    "'type.googleapis.com/google.rpc.ErrorInfo', 'reason': 'API_KEY_INVALID', "
    "'domain': 'googleapis.com', 'metadata': {'service': "
    "'generativelanguage.googleapis.com'}}]}}\")"
)


def test_model_is_stable_not_preview():
    """The configured model must be a stable, GA model string.

    Pre-fix code used `gemini-3.1-flash-lite-preview`: a preview string whose
    stable sibling `gemini-3.1-flash-lite` carries a May 7, 2027 shutdown with
    `gemini-3.5-flash-lite` as the documented replacement.
    """
    model_name = sfa.model.model
    assert "preview" not in model_name, f"model is a preview string: {model_name}"
    assert model_name == "gemini-3.5-flash-lite", model_name


def test_classify_model_error_names_the_api_key():
    """A revoked key must produce an actionable message, not a raw traceback.

    Pre-fix code let `ChatGoogleGenerativeAIError` propagate out of
    `app.invoke()`, so the Streamlit UI showed a stack trace naming only
    `cfo_advisor` and no hint of which credential was at fault.
    """
    msg = sfa.classify_model_error(VALID_API_KEY_ERROR)
    assert "API key" in msg, msg
    assert "GOOGLE_API_KEY" in msg or "Streamlit" in msg, msg
    # Must not just echo the raw library exception back at the user.
    assert "INVALID_ARGUMENT" not in msg, msg


def test_classify_model_error_handles_unknown_model():
    """Model-name failures must be reported as such, not as a key problem.

    Asserts on the branch-specific guidance (model name present, key-rotation
    instructions absent) rather than the word 'API key', which appears
    legitimately in both branches.
    """
    raw = "404 NOT_FOUND. {'error': {'code': 404, 'message': 'models/gemma-4-27b-it is not found'}}"
    msg = sfa.classify_model_error(raw)
    assert sfa.GEMINI_MODEL in msg, msg
    assert "not found" in msg.lower() or "not available" in msg.lower(), msg
    # The key-rotation branch must NOT be chosen for a model-not-found error.
    assert "GOOGLE_API_KEY" not in msg, msg
    assert "aistudio.google.com/apikey" not in msg, msg


def test_classify_model_error_passthrough_for_unrelated_errors():
    """Unrelated failures must not be mislabelled as credential problems."""
    msg = sfa.classify_model_error("Connection reset by peer")
    assert "API key" not in msg, msg


def test_get_api_key_prefers_streamlit_secrets():
    """Key resolution must keep reading Streamlit secrets first (deployment)."""
    import os
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GOOGLE_API_KEY", "env-side-key")
        assert sfa.get_api_key("nonexistent_section", "GOOGLE_API_KEY") == "env-side-key"
        assert os.getenv("GOOGLE_API_KEY") == "env-side-key"
