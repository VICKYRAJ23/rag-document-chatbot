import pytest

from rag.loaders import UnsupportedFileError, load_bytes, load_directory


def test_load_text_bytes_keeps_source():
    docs = load_bytes("notes.txt", b"Hello RAG world")
    assert len(docs) == 1
    assert docs[0].page_content == "Hello RAG world"
    assert docs[0].metadata == {"source": "notes.txt"}


def test_empty_file_returns_no_documents():
    assert load_bytes("empty.md", b"   \n ") == []


def test_unsupported_extension_raises():
    with pytest.raises(UnsupportedFileError):
        load_bytes("image.png", b"\x89PNG")


def test_load_directory_reads_supported_files_only(tmp_path):
    (tmp_path / "a.md").write_text("# Title\nBody")
    (tmp_path / "b.txt").write_text("plain text")
    (tmp_path / "c.csv").write_text("x,y")
    docs = load_directory(tmp_path)
    assert sorted(d.metadata["source"] for d in docs) == ["a.md", "b.txt"]
