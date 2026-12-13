"""Safe, transport-specific errors exposed by the API."""

from __future__ import annotations


class ApiError(Exception):
    """An error with a safe public code, message, and HTTP status."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class UnauthorizedError(ApiError):
    def __init__(self) -> None:
        super().__init__(401, "supervisor_unauthorized", "Supervisor authorization is required.")


class UnknownTicketError(ApiError):
    def __init__(self) -> None:
        super().__init__(404, "unknown_ticket", "Ticket not found.")


class TicketConflictError(ApiError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(409, code, message)


class RunCapacityError(ApiError):
    def __init__(self) -> None:
        super().__init__(
            429,
            "run_capacity_exceeded",
            "Support is busy right now. Please try again in a moment.",
        )
