"""Load PDF, TXT and Markdown files into LangChain Documents."""

from __future__ import annotations

import io
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class UnsupportedFileError(ValueError):
    """Raised for file types the loader does not handle."""


def _pdf_to_documents(stream: io.BytesIO, source: str) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(stream)
    docs = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(page_content=text, metadata={"source": source, "page": page_number})
            )
    return docs


def load_bytes(name: str, data: bytes) -> list[Document]:
    """Load an in-memory file (e.g. a Streamlit upload)."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"{name}: unsupported type {suffix!r}; use one of {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if suffix == ".pdf":
        return _pdf_to_documents(io.BytesIO(data), source=name)
    text = data.decode("utf-8", errors="ignore").strip()
    return [Document(page_content=text, metadata={"source": name})] if text else []


def load_file(path: str | Path) -> list[Document]:
    """Load a single file from disk."""
    path = Path(path)
    return load_bytes(path.name, path.read_bytes())


def load_directory(directory: str | Path) -> list[Document]:
    """Load every supported file in a directory (recursively)."""
    docs: list[Document] = []
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.extend(load_file(path))
    return docs
