"""Streamlit UI: upload documents, build an index, and chat with them.

Run with:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag.chain import RAGChain
from rag.chunking import split_documents
from rag.config import Settings
from rag.llm import get_llm
from rag.loaders import UnsupportedFileError, load_bytes, load_directory
from rag.vectorstore import build_index, get_embeddings

SAMPLE_DOCS = Path(__file__).parent / "sample_docs"

st.set_page_config(page_title="RAG Document Chatbot", page_icon="📄")
settings = Settings()


@st.cache_resource(show_spinner="Loading embedding model…")
def cached_embeddings():
    return get_embeddings(settings)


@st.cache_resource(show_spinner="Loading language model…")
def cached_llm():
    return get_llm(settings)


st.title("📄 RAG Document Chatbot")
st.caption(
    f"Ask questions about your own PDFs and notes. "
    f"LLM backend: **{settings.llm_backend}** · top-k: {settings.top_k}"
)


def index_documents(docs) -> None:
    """Chunk, embed and index the documents, then start a fresh chat."""
    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        st.error("No readable text found in those files.")
        return
    with st.spinner(f"Embedding {len(chunks)} chunks…"):
        index = build_index(chunks, cached_embeddings())
    st.session_state.chain = RAGChain(index, cached_llm(), settings.top_k)
    st.session_state.messages = []
    st.success(f"Indexed {len(docs)} pages/files into {len(chunks)} chunks.")


with st.sidebar:
    st.header("1. Upload documents")
    uploads = st.file_uploader(
        "PDF, TXT or Markdown", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Build index", type="primary", disabled=not uploads):
        docs = []
        for upload in uploads:
            try:
                docs.extend(load_bytes(upload.name, upload.getvalue()))
            except UnsupportedFileError as err:
                st.warning(str(err))
        index_documents(docs)

    st.divider()
    st.caption("No file handy?")
    if st.button("Try the sample document"):
        index_documents(load_directory(SAMPLE_DOCS))
        st.session_state.sample_loaded = True
    if st.session_state.get("sample_loaded"):
        st.caption("Try asking: *What problem does RAG solve?*")

st.header("2. Chat")
if "chain" not in st.session_state:
    st.info("Upload at least one document and click **Build index** to start.")
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask something about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            answer = st.session_state.chain.ask(question)
        st.markdown(answer.text)
        if answer.sources:
            with st.expander("Sources"):
                for number, doc in enumerate(answer.sources, start=1):
                    page = f", page {doc.metadata['page']}" if "page" in doc.metadata else ""
                    st.markdown(f"**[{number}] {doc.metadata.get('source', 'document')}{page}**")
                    snippet = doc.page_content
                    st.caption(snippet[:400] + ("…" if len(snippet) > 400 else ""))
    st.session_state.messages.append({"role": "assistant", "content": answer.text})
