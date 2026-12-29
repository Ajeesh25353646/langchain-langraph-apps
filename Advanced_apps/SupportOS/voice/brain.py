"""Async HTTP client that turns one spoken turn into one SupportOS answer.

The voice channel never re-implements triage/policy/guardrails: it posts the
transcript to the existing ``support_api`` message endpoint and reads the SSE
stream back (token deltas + run_completed + snapshot). One ticket = one
conversation timeline across text and voice.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

REVIEW_PENDING_TEXT = (
    "I have flagged this for our customer executive. A human agent will review "
    "your request and get back to you shortly. This ticket is now on hold."
)
TICKET_RESOLVED_TEXT = (
    "This conversation is already closed. Please start a new chat if you need "
    "more help."
)
REVIEW_LOCKED_TEXT = (
    "This ticket is waiting for a human agent to review it. Please check back "
    "shortly."
)
BRAIN_UNAVAILABLE_TEXT = (
    "Sorry, I could not reach the support system just now. Please try again in "
    "a moment."
)
RUN_FAILED_TEXT = (
    "Sorry, something went wrong while handling that. Could you say it again?"
)
RUN_BUSY_TEXT = (
    "I'm still finishing the previous request. Please give me a moment and try again."
)


@dataclass(frozen=True)
class BrainReply:
    """What the voice pipeline should speak, plus the graph run status."""

    text: str
    status: str  # "complete" | "review" | "error"


class SupportOSBrainError(RuntimeError):
    """Raised when the brain cannot be reached during ticket creation."""


def spoken_text(raw: str) -> str:
    """Clean assistant text so TTS reads it naturally (markdown stripped)."""

    text = re.sub(r"```.*?```", " ", raw, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _last_assistant_message(snapshot: Any) -> str:
    if not isinstance(snapshot, dict):
        return ""
    for message in reversed(snapshot.get("messages") or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return ""


def _last_error_code(body: Any) -> str:
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("code"), str):
            return error["code"]
    return ""


class SupportOSBrain:
    """Minimal async client for the SupportOS FastAPI service."""

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 180.0,
        conflict_timeout_seconds: float = 30.0,
        conflict_retry_seconds: float = 0.35,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._conflict_timeout_seconds = max(0.0, conflict_timeout_seconds)
        self._conflict_retry_seconds = max(0.01, conflict_retry_seconds)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def create_ticket(self) -> str:
        """Create a fresh SupportOS ticket and return its id."""

        try:
            response = await self._client.post(f"{self.base_url}/api/tickets")
        except httpx.HTTPError as exc:
            raise SupportOSBrainError(
                f"SupportOS API unreachable at {self.base_url}: {exc}"
            ) from exc
        if response.status_code >= 400:
            raise SupportOSBrainError(
                f"SupportOS API ticket creation failed with status "
                f"{response.status_code}"
            )
        body = response.json()
        ticket_id = body.get("ticket", {}).get("id") if isinstance(body, dict) else None
        if not isinstance(ticket_id, str) or not ticket_id:
            raise SupportOSBrainError("SupportOS API returned a ticket without an id")
        return ticket_id

    async def ping(self) -> bool:
        try:
            response = await self._client.get(f"{self.base_url}/api/health", timeout=5.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def respond(self, ticket_id: str, message: str) -> BrainReply:
        """Send one user utterance and wait for the finished answer."""

        url = f"{self.base_url}/api/tickets/{ticket_id}/messages"
        logger.info("SupportOS brain turn ticket=%s text=%r", ticket_id[:8], message)
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        deadline = loop.time() + self._conflict_timeout_seconds
        retry_delay = self._conflict_retry_seconds

        while True:
            tokens: list[str] = []
            answer = ""
            status = ""
            snapshot: Any = None
            failed_message = ""

            try:
                async with self._client.stream(
                    "POST", url, json={"message": message, "channel": "voice"}
                ) as response:
                    if response.status_code == 409:
                        raw = await response.aread()
                        try:
                            code = _last_error_code(json.loads(raw or b"{}"))
                        except ValueError:
                            code = ""
                        if code == "review_pending":
                            return BrainReply(REVIEW_LOCKED_TEXT, "review")
                        if code == "ticket_resolved":
                            return BrainReply(TICKET_RESOLVED_TEXT, "error")
                        if code == "ticket_run_in_progress":
                            if loop.time() < deadline:
                                logger.info(
                                    "Voice turn queued behind active run ticket=%s retry_in=%.2fs",
                                    ticket_id[:8],
                                    retry_delay,
                                )
                                await asyncio.sleep(
                                    min(retry_delay, max(0.0, deadline - loop.time()))
                                )
                                retry_delay = min(retry_delay * 1.5, 1.0)
                                continue
                            logger.warning(
                                "SupportOS brain still busy after %.1fs ticket=%s",
                                self._conflict_timeout_seconds,
                                ticket_id[:8],
                            )
                            return BrainReply(RUN_BUSY_TEXT, "error")
                        logger.warning(
                            "SupportOS brain conflict ticket=%s code=%s",
                            ticket_id[:8],
                            code or "unknown",
                        )
                        return BrainReply(RUN_FAILED_TEXT, "error")
                    if response.status_code >= 400:
                        logger.warning(
                            "SupportOS brain HTTP %s ticket=%s",
                            response.status_code,
                            ticket_id[:8],
                        )
                        return BrainReply(RUN_FAILED_TEXT, "error")

                    event_name = ""
                    data_lines: list[str] = []

                    async for line in response.aiter_lines():
                        if line == "":
                            if event_name or data_lines:
                                reply = self._consume_event(
                                    event_name,
                                    "\n".join(data_lines),
                                    tokens,
                                )
                                if reply is not None:
                                    return reply
                                if event_name == "run_completed":
                                    payload = self._safe_json("\n".join(data_lines))
                                    if isinstance(payload, dict):
                                        answer = payload.get("answer") or ""
                                        status = payload.get("status") or "complete"
                                elif event_name == "snapshot":
                                    payload = self._safe_json("\n".join(data_lines))
                                    if isinstance(payload, dict):
                                        snapshot = payload.get("snapshot")
                                elif event_name == "run_failed":
                                    payload = self._safe_json("\n".join(data_lines))
                                    if isinstance(payload, dict):
                                        failed_message = payload.get("message") or ""
                            event_name = ""
                            data_lines = []
                        elif line.startswith("event:"):
                            event_name = line[len("event:"):].strip()
                        elif line.startswith("data:"):
                            data_lines.append(line[len("data:"):].strip())
            except httpx.HTTPError as exc:
                logger.warning(
                    "SupportOS brain request failed ticket=%s: %r",
                    ticket_id[:8],
                    exc,
                )
                return BrainReply(BRAIN_UNAVAILABLE_TEXT, "error")

            if failed_message or status == "failed":
                logger.info(
                    "SupportOS brain failed ticket=%s detail=%r",
                    ticket_id[:8],
                    failed_message[:160],
                )
                return BrainReply(RUN_FAILED_TEXT, "error")
            text = answer or "".join(tokens)
            if status == "review":
                text = text or _last_assistant_message(snapshot) or REVIEW_PENDING_TEXT
            if not text.strip():
                logger.warning("SupportOS brain returned no answer ticket=%s", ticket_id[:8])
                return BrainReply(RUN_FAILED_TEXT, "error")
            spoken = spoken_text(text)
            logger.info(
                "SupportOS brain reply ticket=%s status=%s elapsed=%.2fs text=%r",
                ticket_id[:8],
                status or "complete",
                loop.time() - started_at,
                spoken[:240],
            )
            return BrainReply(spoken, status or "complete")

    @staticmethod
    def _safe_json(raw: str) -> Any:
        if not raw.strip():
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return None

    def _consume_event(
        self, event_name: str, raw_data: str, tokens: list[str]
    ) -> BrainReply | None:
        if event_name == "token":
            payload = self._safe_json(raw_data)
            if isinstance(payload, dict) and isinstance(payload.get("delta"), str):
                tokens.append(payload["delta"])
            return None
        if event_name == "run_completed":
            payload = self._safe_json(raw_data)
            if not isinstance(payload, dict):
                return None
            answer = payload.get("answer") if isinstance(payload.get("answer"), str) else ""
            status = payload.get("status") or "complete"
            text = answer or "".join(tokens)
            if status == "review":
                # The graph interrupted at human_review: the transfer message
                # lives in the snapshot's last assistant message, not tokens.
                pass  # completed in respond() after snapshot handling
            elif text.strip():
                # Note: return only when complete and non-empty; else let
                # snapshot/run_failed handling decide.
                return BrainReply(spoken_text(text), status)
        return None
