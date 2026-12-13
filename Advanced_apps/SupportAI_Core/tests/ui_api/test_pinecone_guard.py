import pytest

from support_api.pinecone_guard import require_existing_pinecone_index

EXPECTED_INDEX_NAME = "support-kb-bge-base-768-v2"


def test_present_index_passes_when_required() -> None:
    require_existing_pinecone_index(
        existing_index_names=["other-index", EXPECTED_INDEX_NAME],
        expected_index_name=EXPECTED_INDEX_NAME,
        require_existing=True,
    )


def test_absent_index_raises_when_required() -> None:
    with pytest.raises(RuntimeError, match=EXPECTED_INDEX_NAME):
        require_existing_pinecone_index(
            existing_index_names=["other-index"],
            expected_index_name=EXPECTED_INDEX_NAME,
            require_existing=True,
        )


def test_absent_index_passes_when_not_required() -> None:
    require_existing_pinecone_index(
        existing_index_names=["other-index"],
        expected_index_name=EXPECTED_INDEX_NAME,
        require_existing=False,
    )
