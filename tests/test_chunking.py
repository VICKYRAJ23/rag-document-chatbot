import pytest
from langchain_core.documents import Document

from rag.chunking import split_documents


def test_long_document_is_split_with_ids_and_metadata():
    text = " ".join(f"Sentence number {i} about retrieval." for i in range(200))
    chunks = split_documents([Document(page_content=text, metadata={"source": "a.txt"})], 300, 50)

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["source"] == "a.txt" for c in chunks)


def test_short_document_stays_whole():
    chunks = split_documents([Document(page_content="short")], 300, 50)
    assert len(chunks) == 1


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        split_documents([Document(page_content="x")], 100, 100)
