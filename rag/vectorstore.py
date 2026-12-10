"""Embeddings and the FAISS vector index."""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config import Settings


def get_embeddings(settings: Settings) -> Embeddings:
    """Sentence-transformer embeddings (runs locally, no API key needed)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_index(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    if not chunks:
        raise ValueError("No text found in the documents; nothing to index.")
    return FAISS.from_documents(chunks, embeddings)


def save_index(index: FAISS, directory: str | Path) -> None:
    index.save_local(str(directory))


def load_index(directory: str | Path, embeddings: Embeddings) -> FAISS:
    # The index is created by this app on your own machine, so loading it is safe.
    return FAISS.load_local(
        str(directory), embeddings, allow_dangerous_deserialization=True
    )
