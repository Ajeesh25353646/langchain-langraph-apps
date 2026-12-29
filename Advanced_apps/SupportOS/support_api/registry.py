"""Single-process presentation metadata for SupportOS tickets."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal

from .errors import TicketConflictError, UnknownTicketError

Rating = Literal["thumbs_up", "thumbs_down"]


@dataclass(frozen=True)
class TicketRecord:
    id: str
    created_at: str
    resolved: bool = False
    rating: Rating | None = None
    feedback_comment: str | None = None
    supervisor_notes: str | None = None


class TicketRegistry:
    """Thread-safe metadata with the same lifetime as ``MemorySaver``."""

    def __init__(
        self,
        execution_timeout_seconds: float = 10.0,
        lifecycle_timeout_seconds: float = 10.0,
    ) -> None:
        self._execution_timeout_seconds = execution_timeout_seconds
        self._lifecycle_timeout_seconds = lifecycle_timeout_seconds
        self._tickets: dict[str, TicketRecord] = {}
        self._lifecycle_locks: dict[str, threading.RLock] = {}
        self._execution_locks: dict[str, threading.BoundedSemaphore] = {}
        self._lock = threading.Lock()

    def _execution_semaphore(self, ticket_id: str) -> threading.BoundedSemaphore:
        self.require(ticket_id)
        with self._lock:
            return self._execution_locks.setdefault(ticket_id, threading.BoundedSemaphore(1))

    @contextmanager
    def execution_lock(self, ticket_id: str) -> Iterator[None]:
        """Serialize graph execution and mutations for one ticket."""
        semaphore = self._execution_semaphore(ticket_id)
        if not semaphore.acquire(timeout=self._execution_timeout_seconds):
            raise TicketConflictError(
                "ticket_busy", "This ticket is busy. Please try again."
            )
        try:
            yield
        finally:
            semaphore.release()

    def try_acquire_execution(self, ticket_id: str) -> bool:
        return self._execution_semaphore(ticket_id).acquire(blocking=False)

    def release_execution(self, ticket_id: str) -> None:
        self._execution_semaphore(ticket_id).release()

    @contextmanager
    def lifecycle_lock(self, ticket_id: str) -> Iterator[None]:
        """Serialize state checks and side effects for one ticket."""
        self.require(ticket_id)
        with self._lock:
            lock = self._lifecycle_locks.setdefault(ticket_id, threading.RLock())
        if not lock.acquire(timeout=self._lifecycle_timeout_seconds):
            raise TicketConflictError(
                "ticket_busy", "This ticket is busy. Please try again."
            )
        try:
            yield
        finally:
            lock.release()

    def create(self) -> TicketRecord:
        ticket = TicketRecord(
            id=str(uuid.uuid4()),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._tickets[ticket.id] = ticket
        return ticket

    def require(self, ticket_id: str) -> TicketRecord:
        try:
            uuid.UUID(ticket_id)
            ticket = self._tickets[ticket_id]
        except (ValueError, KeyError, AttributeError):
            raise UnknownTicketError() from None
        return ticket

    def resolve(self, ticket_id: str) -> TicketRecord:
        with self._lock:
            ticket = self.require(ticket_id)
            resolved = replace(ticket, resolved=True)
            self._tickets[ticket_id] = resolved
        return resolved

    def save_supervisor_notes(self, ticket_id: str, notes: str) -> TicketRecord:
        """Store supervisor notes as presentation metadata.

        Deliberately avoids ``graph.update_state``: updating an interrupted
        LangGraph thread can clear its pending tasks and destroy a pending
        human review.
        """
        with self._lock:
            ticket = self.require(ticket_id)
            updated = replace(ticket, supervisor_notes=notes)
            self._tickets[ticket_id] = updated
        return updated

    def submit_feedback(
        self,
        ticket_id: str,
        rating: Rating,
        comment: str | None,
    ) -> TicketRecord:
        if rating not in {"thumbs_up", "thumbs_down"}:
            raise ValueError("Unsupported feedback rating.")
        with self._lock:
            ticket = self.require(ticket_id)
            if ticket.rating is not None:
                raise TicketConflictError(
                    "feedback_already_submitted",
                    "Feedback has already been submitted for this ticket.",
                )
            updated = replace(
                ticket,
                rating=rating,
                feedback_comment=comment.strip() if comment else None,
            )
            self._tickets[ticket_id] = updated
        return updated
