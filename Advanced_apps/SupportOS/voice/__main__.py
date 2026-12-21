"""Entrypoint: ``python -m voice`` or ``uvicorn voice.app:create_voice_app --factory``."""

from __future__ import annotations

import logging
import os

import uvicorn


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:  # noqa: BLE001 - dotenv is optional
        pass
    host = os.environ.get("SUPPORTOS_VOICE_HOST", "0.0.0.0")
    port = int(os.environ.get("SUPPORTOS_VOICE_PORT", "8100"))
    uvicorn.run("voice.app:create_voice_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    main()
