import threading
import time
from datetime import datetime
from uuid import UUID

import pytest

from support_api.errors import TicketConflictError, UnknownTicketError
from support_api.registry import TicketRegistry


def test_create_returns_unique_uuid_backed_tickets() -> None:
    registry = TicketRegistry()

    first = registry.create()
    second = registry.create()

    assert first.id != second.id
    assert str(UUID(first.id)) == first.id
    assert registry.require(first.id) == first
    assert first.resolved is False
    assert first.rating is None
    assert first.feedback_comment is None
    assert datetime.fromisoformat(first.created_at).tzinfo is not None


@pytest.mark.parametrize("ticket_id", ["missing", "not-a-uuid"])
def test_require_rejects_unknown_or_malformed_ids(ticket_id: str) -> None:
    with pytest.raises(UnknownTicketError) as error:
        TicketRegistry().require(ticket_id)

    assert error.value.status_code == 404
    assert error.value.code == "unknown_ticket"


def test_resolve_persists_presentation_state() -> None:
    registry = TicketRegistry()
    ticket = registry.create()

    resolved = registry.resolve(ticket.id)

    assert resolved.resolved is True
    assert registry.require(ticket.id).resolved is True


def test_negative_feedback_stores_comment_and_rejects_duplicates() -> None:
    registry = TicketRegistry()
    ticket = registry.create()

    updated = registry.submit_feedback(ticket.id, "thumbs_down", "  Too slow  ")

    assert updated.rating == "thumbs_down"
    assert updated.feedback_comment == "Too slow"
    with pytest.raises(TicketConflictError) as error:
        registry.submit_feedback(ticket.id, "thumbs_up", None)
    assert error.value.status_code == 409
    assert error.value.code == "feedback_already_submitted"


def _hold_lock(registry: TicketRegistry, lock_name: str, ticket_id: str):
    entered = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with getattr(registry, lock_name)(ticket_id):
            entered.set()
            release.wait(2)

    thread = threading.Thread(target=hold)
    thread.start()
    assert entered.wait(1)
    return thread, release


def test_execution_lock_times_out_while_held_and_succeeds_after_release() -> None:
    registry = TicketRegistry(
        execution_timeout_seconds=0.05, lifecycle_timeout_seconds=0.05
    )
    ticket = registry.create()
    thread, release = _hold_lock(registry, "execution_lock", ticket.id)

    started = time.monotonic()
    with pytest.raises(TicketConflictError) as error:
        with registry.execution_lock(ticket.id):
            pass
    elapsed = time.monotonic() - started

    assert error.value.status_code == 409
    assert error.value.code == "ticket_busy"
    assert error.value.message == "This ticket is busy. Please try again."
    assert elapsed < 1

    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive()

    with registry.execution_lock(ticket.id):
        pass


def test_lifecycle_lock_times_out_while_held_and_succeeds_after_release() -> None:
    registry = TicketRegistry(
        execution_timeout_seconds=0.05, lifecycle_timeout_seconds=0.05
    )
    ticket = registry.create()
    thread, release = _hold_lock(registry, "lifecycle_lock", ticket.id)

    started = time.monotonic()
    with pytest.raises(TicketConflictError) as error:
        with registry.lifecycle_lock(ticket.id):
            pass
    elapsed = time.monotonic() - started

    assert error.value.status_code == 409
    assert error.value.code == "ticket_busy"
    assert error.value.message == "This ticket is busy. Please try again."
    assert elapsed < 1

    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive()

    with registry.lifecycle_lock(ticket.id):
        pass


def test_execution_semaphore_is_bounded() -> None:
    registry = TicketRegistry()
    ticket = registry.create()

    assert registry.try_acquire_execution(ticket.id) is True
    registry.release_execution(ticket.id)
    with pytest.raises(ValueError):
        registry.release_execution(ticket.id)
