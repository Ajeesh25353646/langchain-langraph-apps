"""Fail-fast guard for the expected production Pinecone index."""

from __future__ import annotations

from collections.abc import Collection


def require_existing_pinecone_index(
    *,
    existing_index_names: Collection[str],
    expected_index_name: str,
    require_existing: bool,
) -> None:
    """Raise if production expects an existing index that is missing.

    When ``require_existing`` is false this is a no-op, preserving the
    one-time local create/populate seeding path.
    """
    if require_existing and expected_index_name not in existing_index_names:
        raise RuntimeError(
            f"Expected existing Pinecone index '{expected_index_name}' was not found. "
            "Refusing to create or seed a new index (SUPPORTOS_EXPECT_EXISTING_PINECONE_INDEX=1)."
        )
