#!/usr/bin/env python3
"""Phase-1 feedback loop for the forex-advisor-agent Gemini failure.

One command, red/green, agent-runnable:

    GOOGLE_API_KEY=<key> python3 debug/repro_key_model.py [model]

Exits 0  -> model answered (green)
Exits 1  -> API_KEY_INVALID (the user's exact symptom)
Exits 2  -> model name not found (the second, latent bug)
Exits 3  -> any other API error

The key is only ever read from the environment; it is never printed.
"""
import json
import os
import sys

import requests

MODEL_DEFAULT = "gemini-3.5-flash-lite"  # what the deployed app now asks for
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else MODEL_DEFAULT
    key = os.environ.get("GOOGLE_API_KEY", "")
    if not key:
        print("RESULT=3 no GOOGLE_API_KEY in environment")
        return 3

    try:
        resp = requests.post(
            URL.format(model=model),
            params={"key": key},
            json={"contents": [{"parts": [{"text": "say OK"}]}]},
            timeout=30,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"RESULT=3 transport error: {type(exc).__name__}: {exc}")
        return 3

    body = resp.text
    try:
        payload = resp.json()
        reason = payload.get("error", {}).get("details", [{}])[0].get("reason")
        status = payload.get("error", {}).get("status")
        message = payload.get("error", {}).get("message", "")
    except Exception:  # noqa: BLE001
        payload, reason, status, message = {}, None, None, body[:300]

    print(f"HTTP={resp.status_code} status={status} reason={reason}")
    print(f"MESSAGE={message[:300]}")

    if resp.status_code == 200:
        print("RESULT=0 GREEN model answered")
        return 0
    if reason == "API_KEY_INVALID":
        print("RESULT=1 RED API key not valid")
        return 1
    if status == "NOT_FOUND":
        print(f"RESULT=2 RED model '{model}' not found")
        return 2
    print(f"RESULT=3 RED other error: {json.dumps(payload)[:300]}")
    return 3


if __name__ == "__main__":
    sys.exit(main())
